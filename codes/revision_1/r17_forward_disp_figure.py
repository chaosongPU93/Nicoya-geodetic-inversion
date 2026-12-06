# Forward surface displacements for the slab/wedge (S) and amplified 3D models, and their difference (3D - S),
# for the prescribed back-slip on the irregular interface of Figure 3 (stripes, az 33.5, ms 0.08, consistent forward).
# Setup cells (1, 2, 4-8, 10, 11, 13, 14, 16) are copied from plt_syn_slip_az_consistfwd_nicoyaCK_locking.ipynb
# (the notebook that produced Figure 3); only the plotting function at the end is new.
# Run from codes/ in the pygmt env:  python revision_1/r17_forward_disp_figure.py
import sys, os
sys.path.insert(0, "/home/staff/chao/SSEinv/Nicoya/codes")
os.chdir("/home/staff/chao/SSEinv/Nicoya/codes")
# ---- notebook cell 1
# Load libraries
import numpy as np
import pygmt
import matplotlib.pyplot as plt
import pandas as pd
import utils_plot as utp
import meshio

import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

# ---- notebook cell 2
# work dir
datadir = "/home/staff/chao/SSEinv/Nicoya/"

# Define folder to save the figures
figpath = "/home/staff/chao/SSEinv/Nicoya/codes/revision_1/"
os.makedirs(figpath, exist_ok=True)

# flag to indicate whether to save figures
# flag_savefig = True
flag_savefig = False

# flag to indicate the inversion scheme
inv_scheme = "_az"   # to indicate that the inversion fixed the azimuth of slip

# Define the inversion results path
resultpath = "syn_slip/"

# define mesh name
# meshname = "nicoya"  # larger fault interface
# meshname = "nicoya2"   # This has a smaller fault interface
# meshname = "nicoyaCK"   # local interface model from C. Kyriakopoulos_etal2015JGRSE
# meshname = "nicoyaCK2"   # same as above but 5-km mesh size on fault
# meshname = "nicoyaCK3"   # fault zone extended to the whole subduction zone
# meshname = "nicoyaCK4"   # same as CK2, but connecting the trench nowprint(meshname)

# Meshes with even top boundary at 0 depth
# meshname = "nicoyaCKden_sm"   # based on nicoyaCK3 or 4, but denser mesh size, and smaller fault zone
# meshname = "nicoyaCKden_all"   # based on nicoyaCK3 or 4, but denser mesh size, and all subduction interface

# Mesh with uneven top boundary, left at mean trench depth ~7 km, right at 0 km
meshname = "nicoyaCKden_une_sm"   # uneven top boundary, smaller fault zone, counterpart to 'nicoyaCKden_sm'
# meshname = "nicoyaCKden_une_all"   # uneven top boundary, all subduction interface, counterpart to 'nicoyaCKden_all'

# Flag to indicate if using uneven mesh (will be set automatically based on meshname)
use_uneven_mesh = "une" in meshname

print(meshname)

# # Read the plate interface file
# plate_file = "plateinterface/nicoya_slab2_100_10_10.txt"
# df_plate = utp.parse_plate_interface_file(datadir + plate_file)
# depths = np.array(df_plate['dep'].unique())
# print("depths:", depths)

# Read the mesh file for generating the slab interface
mesh_file = "Kyriakopoulos2016JGR/Nicoya_interface.e"
mesh = meshio.read(datadir + mesh_file)
points = mesh.points  # shape (n_points, 3)
df_plate = pd.DataFrame(points, columns=["x", "y", "z"])
# define the centroid of relative coordinates that is consistent with mesh
lon0, lat0 = -84, 7     # reference point (center of projection)
# convert to relative locations in meters, and then rotate
rot = 45  # rotation angle in degrees, positive is CCW
df_plate['lon'], df_plate['lat'] = utp.ckm2LLd(df_plate['x'], df_plate['y'], lon0, lat0, -rot)
df_plate['z'] = df_plate['z'] /1e3  
# print(df_plate.head())

# Read the trench file
# trench_file = "/home/staff/chao/SSEinv/Nicoya/Kyriakopoulos2016JGR/trench_geo.txt"
# trench = pd.read_csv(trench_file, sep=r'\s+', names=['lon', 'lat'])
trench_file = "/home/staff/chao/SSEinv/Nicoya/Kyriakopoulos2016JGR/trench_xyz.txt"
trench = pd.read_csv(trench_file, sep=r'\s+', names=['x', 'y'])
trench['lon'], trench['lat'] = utp.ckm2LLd(trench['x'], trench['y'], lon0, lat0, -rot)
# print(trench.head())

# anaysis type, locking or coseismic?
type = "locking"  # "locking" or "coseismic"
# type = "coseismic"

# whethere the synthetics are polluted
pollute = True  # True or False
# pollute = False
print(pollute)

# noise std type, either 'uniform' or 'datastd'
pollute_type = 'uniform'  # uniform noise for all stations
# pollute_type = 'datastd'  # use the data standard deviation as noise std
print(pollute_type)

m2mm = 1e3  # meter to mm
km2m = 1e3   # km to m

if type == "locking":
       # read in the lon and lat of stations
       # obs_file = "data/Feng_etal_JGR_2012table1.csv" # original data from Feng et al. 2012
       obs_file = "data/Kyriakopoulos_novolcano.csv"    # same as above, but with volcano sites removed

       # note that the height is in m, Dt in years, the original displacement data is in mm/yr
       # the disp relative to the stable Caribbean plate will be used in the inversion
       # From ACOS to VENA are Campaign Sites; From BIJA to VERA are Continuous Sites; From AROL to WARN are Volcano Sites
       df = pd.read_csv(datadir + obs_file, sep=",", skiprows=1, \
                     names=['site', 'lat', 'lon', 'height', 'Dt', 'Days', \
                            'vy_ITRF05', 'vy_std_ITRF05', 'vx_ITRF05', 'vx_std_ITRF05', 'vz_ITRF05', 'vz_std_ITRF05', \
                            'vy_Car', 'vy_std_Car', 'vx_Car', 'vx_std_Car', 'vz_Car', 'vz_std_Car'])
       df['lon'] = -1*df['lon'] # convert to east positive, as the original data is west positive
       # Convert mm to m, needed for inversion
       cols_to_convert = ['vy_ITRF05', 'vy_std_ITRF05', 'vx_ITRF05', 'vx_std_ITRF05', 'vz_ITRF05', 'vz_std_ITRF05', \
                     'vy_Car', 'vy_std_Car', 'vx_Car', 'vx_std_Car', 'vz_Car', 'vz_std_Car']
       df[cols_to_convert] = df[cols_to_convert] / m2mm  # Convert mm to m

       # displacement noise standard deviations, in m 
       if pollute:
              if pollute_type == 'uniform':
                     noise_std_h = 0.5 * (df['vx_std_Car'].mean() + df['vy_std_Car'].mean()) 
                     noise_std_v = df['vz_std_Car'].mean()
                     error_e, error_n, error_v  = noise_std_h, noise_std_h, noise_std_v
                     
              elif pollute_type == 'datastd':
                     error_e, error_n, error_v = df['vx_std_Car'], df['vy_std_Car'], df['vz_std_Car']
                     
       else:
              error_e, error_n, error_v = df['vx_std_Car']*0, df['vy_std_Car']*0, df['vz_std_Car']*0

else:
       obs_file = "data/Protti_etal_2014_tableS1.csv"
       # note that the height is in m, duration and dates are in yr, and the displacements and errors are already in m
       # From BAGA to VENA are Campaign Sites; From BIJA to VERA are Continuous Sites; From AROL to WARN are Volcano Sites
       df = pd.read_csv(datadir + obs_file, sep=",", skiprows=1, \
                     names=['site', 'lon', 'lat', 'elv', 'ux', 'uy', 'uz', \
                            'ux_std', 'uy_std', 'uz_std', 'date0', 'date1', 'duration'])
       
       # displacement noise standard deviations
       if pollute:
              noise_std_h = 0.5 * (df['ux_std'].mean() + df['uy_std'].mean())
              error_e, error_n, error_v  = noise_std_h, noise_std_h, noise_std_h
       else:
              error_e, error_n, error_v = df['ux_std'], df['uy_std'], df['uz_std']

# print(df.head())  # Preview the data
print(df['lon'].min(), df['lon'].max(), df['lat'].min(), df['lat'].max())
print("Displacement noise std: ", error_e.mean(), error_n.mean(), error_v.mean())

# ---- notebook cell 4
# a catalog Holocene volcanoes
volcano_file = "data/GVP_Holocene_Volcano_loc.csv" 
volcano = pd.read_csv(datadir + volcano_file, sep=",", skiprows=1, \
                      names=['id', 'lat', 'lon', 'elv'])
# Show first few rows
print(volcano.head())

region=[-87, -84, 8.5, 11.5]    # suitable region for chopping the plate interface grid file 
region1=[-86.75, -84.4, 8.75, 11.25]    # suitable region for chopping the plate interface grid file 
# region=[-88, -83, 6, 14]    # suitable region for chopping the plate interface grid file 

volcano = volcano[
    (volcano['lat'] >= region[2]) & (volcano['lat'] <= region[3]) &
    (volcano['lon'] >= region[0]) & (volcano['lon'] <= region[1])
]

# ---- notebook cell 5
### Choose the slip model, all models are in m_dip direction, and m_strike = 0
### All are offseted a little along dip due to the plate shape from CK
# slipmodel = 1     # along-strike 3-stripe pattern, shallow-middle-deep
slipmodel = 2     # along-strike 2-stripe pattern with gap, shallow-deep 
# slipmodel = 3     # along-strike 1-stripe pattern, complementary of model 2, middle
# slipmodel = 4     # checkerboard pattern in strike-dip direction
# slipmodel = 5     # checkerboard pattern in x and y direction  
# slipmodel = 6     # same as model 4, but amp up to 1 m rather than V_norm=78.5 mm
# slipmodel = 7     # 2D Gaussian where the contours are circular, within range of 0 and max

# ============================================================
# AZIMUTH SLIP PRESCRIPTION PARAMETERS
# slip direction fixed to a geographic azimuth (N45E = plate convergence)
# rather than averaged local down-dip direction
# ============================================================
# slip_azimuth_deg  = 45.0   # CW from North; N45E = Cocos-Caribbean trench-normal convergence
# slip_azimuth_deg  = 26.0   # CW from North; N26E = roughly is oblique convergence
slip_azimuth_deg  = 33.5   # CW from North; N33.5E, a little oblique convergence

V_norm = 78.5   # in mm
V_para = 27
V_para_const = 11

if slip_azimuth_deg == 45.0:
    amp = V_norm  # 78.5 mm
elif slip_azimuth_deg == 26.0:
    amp = round(np.sqrt(V_norm**2+V_para**2))  # about 83 mm
elif slip_azimuth_deg == 33.5:
    amp = round(np.sqrt(V_norm**2+(V_para-V_para_const)**2))  # about 80 mm

amp = amp / 1e3     # convert mm to m


if slipmodel == 1:
    # Stripe pattern in m_dip, along-strike, 3-stripe, shallow-middle-deep; m_strike = 0
    # amp = V_norm   # interseismic coupling case, max == complete coupling of 1 == the trench-normal long-term loading
    x_len = 35e3     # width of each rectangle in x direction
    dx = 25e3  # gap between rectangles
    x0 = 0e3     # x center of the pattern
    y0 = -5e3     # y center of the pattern
    # y0 = 10e3     # y center of the pattern
    # pattern_rot_deg = 45.0  # rotation angle in degrees (counter-clockwise positive)
    pattern_rot_deg = 0.0  # rotation angle in degrees (counter-clockwise positive)

    slip_str_gt = (
        # f"_stripe_x{x0/km2m:g}_y{y0/km2m:g}"
        f"_lx{x_len/km2m:g}_dx{dx/km2m:g}"
        f"_rot{pattern_rot_deg:g}_ms{amp:g}"
    )

elif slipmodel == 2:
    # Stripe pattern in m_dip, along-strike, 2-stripe, shallow-deep; m_strike = 0
    # amp = V_norm   # interseismic coupling case, max == complete coupling of 1 == the trench-normal long-term loading
    x_len = 80e3     # width of each rectangle in dip direction
    y_len = 300e3   # length of each rectangle in strike direction  
    dx = 35e3  # gap between rectangles
    stripe_spacing = x_len + dx  # center-to-center distance between rectangles in dip direction
    x0 = 0     # x center of the pattern
    y0 = -45e3     # y center of the pattern
    pattern_rot_deg = 0.0  # rotation angle in degrees (counter-clockwise positive)

    # y_len = 240e3   # length of each rectangle in strike direction  
    # dx = 40e3  # gap between rectangles
    # y0 = -40e3     # y center of the pattern
    # zmin = -70e3
    # zmax = 0

    slip_str_gt = (
        f"_stripe_x{x0/km2m:g}_y{y0/km2m:g}"
        f"_lx{x_len/km2m:g}_dx{dx/km2m:g}"
        f"_rot{pattern_rot_deg:g}_ms{amp:g}_az{slip_azimuth_deg:g}"
    )

elif slipmodel == 3:
    # Stripe pattern in m_dip, along-strike, 1-stripe, middle, complementary of model 2; m_strike = 0
    # amp = V_norm   # interseismic coupling case, max == complete coupling of 1 == the trench-normal long-term loading
    x_len = 40e3     # width of each rectangle in dip direction
    y_len = 300e3   # length of each rectangle in strike direction  
    dx = 100e3  # gap between rectangles
    stripe_spacing = x_len + dx  # center-to-center distance between rectangles in dip direction
    x0 = 0     # x center of the pattern
    y0 = 12.5e3     # y center of the pattern
    pattern_rot_deg = 0.0  # rotation angle in degrees (counter-clockwise positive)
    
    # y_len = 240e3   # length of each rectangle in strike direction  
    # zmin = -70e3
    # zmax = 0
    
    slip_str_gt = (
        f"_stripe_x{x0/km2m:g}_y{y0/km2m:g}"
        f"_lx{x_len/km2m:g}_dx{dx/km2m:g}"
        f"_rot{pattern_rot_deg:g}_ms{amp:g}"
    )

elif slipmodel == 4:
    # Checkerboard pattern in m_dip, in strike-dip direction; m_strike = 0
    # amp = V_norm   # interseismic coupling case, max == complete coupling of 1 == the trench-normal long-term loading
    dx = 35e3  # grid spacing in x direction, \lamda_x = 2*dx
    dy = 35e3  # spacing in y direction, \lamda_y = 2*dy
    x0 = -20e3  # offset along strike
    y0 = -60e3  # offset along dip
    pattern_rot_deg = 45  # 45° counterclockwise
    zmin = -70e3
    zmax = 0
    smin = -120e3
    smax = 120e3
    # slip_str_gt = f"_check_x{x0/km2m:g}_y{y0/km2m:g}_dx{dx/km2m:g}_dy{dy/km2m:g}_rot{pattern_rot_deg:g}_ms{amp:g}"    
    slip_str_gt = (
        f"_check_x{x0/km2m:g}_y{y0/km2m:g}_dx{dx/km2m:g}_dy{dy/km2m:g}"
        f"_rot{pattern_rot_deg:g}_ms{amp:g}_az{slip_azimuth_deg:g}"
    )

elif slipmodel == 5:
    # Checkerboard pattern in m_dip, in x-y (N and E) direction; m_strike = 0,
    # given the strike direction is almost 45 deg, pattern is the same along dip
    amp = V_norm   # interseismic coupling case, max == complete coupling of 1 == the trench-normal long-term loading
    dx = 30e3  # grid spacing in x direction, \lamda_x = 2*dx
    dy = 30e3  # spacing in y direction, \lamda_y = 2*dy
    x0 = 20e3  # offset along strike
    y0 = -15e3  # offset along dip
    pattern_rot_deg = 0
    zmin = -70e3
    zmax = 0
    smin = -120e3
    smax = 120e3
    slip_str_gt = f"_check_x{x0/km2m:g}_y{y0/km2m:g}_dx{dx/km2m:g}_dy{dy/km2m:g}_rot{pattern_rot_deg:g}_ms{amp:g}"    

elif slipmodel == 6:
    # Checkerboard pattern in m_dip, in strike-dip direction; m_strike = 0
    amp = 1   # interseismic coupling case, max == complete coupling of 1 == the trench-normal long-term loading
    dx = 35e3  # grid spacing in x direction, \lamda_x = 2*dx
    dy = 35e3  # spacing in y direction, \lamda_y = 2*dy
    x0 = -20e3  # offset along strike
    y0 = -60e3  # offset along dip
    pattern_rot_deg = 45  # 45° counterclockwise
    zmin = -70e3
    zmax = 0
    smin = -120e3
    smax = 120e3
    slip_str_gt = f"_check_x{x0/km2m:g}_y{y0/km2m:g}_dx{dx/km2m:g}_dy{dy/km2m:g}_rot{pattern_rot_deg:g}_ms{amp:g}"    

elif slipmodel == 7:
    # Define true model, m_strike = 0, m_dip = 2D Gaussian where the contours are circular, within range of 0 and max
    amp = V_norm   # interseismic coupling case, max == complete coupling of 1 == the trench-normal long-term loading
    x0_lon, y0_lat = -85.5, 10     # center of the pattern, in lon-lat degrees
    x_rot, y_rot  = utp.LL2ckmd(x0_lon, y0_lat, lon0, lat0, rot)
    x0, y0 = 130e3, 350e3  # offset for x and y coordinates, in m
    x0, y0 = (x_rot - x0), (y_rot - y0)   # offset to match the mesh coordinates
    sigma = 10e3  # the Gaussian would be nearly 0 at +- 3*sigma
    slip_str_gt = f"_gauss_x{round(x0/km2m):g}_y{round(y0/km2m):g}_s{sigma/km2m:g}_rs{amp:g}"


slip_str_gt1 = slip_str_gt  #with no pollution

if pollute:
    if pollute_type == 'uniform':
        slip_str_gt = slip_str_gt + "_pou"
    
    elif pollute_type == 'datastd':
        slip_str_gt = slip_str_gt + "_pod"

print("Slip model string:", slip_str_gt)

# ── Pattern naming for cf scheme (used in L-curve filenames; harmless for single-gamma) ──
if slipmodel == 1:
    slip_pattern = "stripe"; pattern_option = 2
elif slipmodel == 2:
    slip_pattern = "stripe"; pattern_option = 1   # 2-stripe shallow-deep
elif slipmodel == 3:
    slip_pattern = "stripe"; pattern_option = 2   # 1-stripe intermediate
elif slipmodel in (4, 5, 6):
    slip_pattern = "checker"; pattern_option = 1
else:
    slip_pattern, pattern_option = "stripe", 1
print("slip_pattern =", slip_pattern, "  pattern_option =", pattern_option)


# ---- notebook cell 6
# Define the expression of the shear modulus
def mu_expression(m):
    mu = 20*(2. + np.tanh(m))
    return mu

# background shear modulus
mu_b = 0   # 40 GPa
mu_background = mu_expression(mu_b)

# shear modulus for the lower (subducting) plate
mu_l = 0.9730 # ~55 GPa
mu_lower = mu_expression(mu_l)

# shear modulus for the upper (overriding) plate
mu_u = -0.9730  # ~25 GPa
# mu_u = mu_b
mu_upper = mu_expression(mu_u)

# shear modulus for volcanoes
# mu_v = -0.9730  # ~25 GPa
mu_v = 0
mu_volcano = mu_expression(mu_v) 

if mu_v == 0:
    # string for the homogeneous solution
    homo_str = f"_mul{round(mu_expression(0))}u{round(mu_expression(0))}"
    # string for the contrast between slab and wedge
    sw_str  = f"_mul{round(mu_expression(mu_l))}u{round(mu_expression(mu_u))}"
    # string for the original 3d model
    het3d_str_ori = f"_DeShon3D_ref1D_{round(1.0)}_hull"
    # string for the 3d model, value multiplied by 4, relative a reference
    # contrast_factor = 4.0  # amplification factor, too extreme, needs clipping, and not adopted since 03/05/2026
    contrast_factor = 2.5  # amplification factor, more reasonable, and adopted since 03/05/2026
    if not use_uneven_mesh:
        het3d_str = f"_DeShon3D_ref_{round(contrast_factor)}"
    else:
        # het3d_str = f"_DeShon3D_ref_{round(contrast_factor)}_hull"
        het3d_str = f"_DeShon3D_ref1D_{round(contrast_factor)}_hull"
        # het3d_str_4 = f"_DeShon3D_ref1D_{round(4.0)}_hull"

        CG_mu_deg = 2   # 1 for hom or SW, 2 for 3D
        if CG_mu_deg == 2:
            het3d_str = het3d_str + f"_CG{CG_mu_deg}"
            het3d_str_ori = het3d_str_ori + f"_CG{CG_mu_deg}"

else:
    print( "The shear modulus for the upper plate mu = %.1f and lower plate mu = %.1f and volcano mu = %.1f" %(mu_upper, mu_lower, mu_volcano) )
    sw_str  = f"_mul{round(mu_expression(mu_l))}u{round(mu_expression(mu_u))}v{round(mu_expression(mu_v))}"
    # string for the homogeneous solution
    homo_str = f"_mul{round(mu_expression(0))}u{round(mu_expression(0))}v{round(mu_expression(0))}"

print(homo_str)
print(sw_str)
print(het3d_str_ori)
print(het3d_str)

# ---- notebook cell 7
# Define the reference point (center of the projection)
lon0, lat0 = -84, 7     # reference point (center of projection)
rot = 45                # rotation angle in degrees, positive is CCW
x0, y0 = 130e3, 350e3   # offset in m (matches mesh)

# Load the fault geometry (every 3rd line of fault_geometry_*.txt is the centroid coord block)
outFileName = 'fault_geometry_' + meshname + '.txt'
loc_f = pd.read_csv(datadir + resultpath + outFileName, sep=r'\s+',
                    skiprows=lambda x: x % 3 != 1,
                    names=['xf', 'yf', 'zf'])
loc_f = loc_f / km2m

# Inverse projection to lon/lat
loc_f['lon'], loc_f['lat'] = utp.ckm2LLd(loc_f['xf']*km2m+x0, loc_f['yf']*km2m+y0,
                                         lon0, lat0, -rot)
print(loc_f[['lon', 'lat']].head())

# ── Ground-truth slip from cf forward (slip_true_cf_*.txt) ───────────────────
# Columns: xf yf zf m_phys s_strike s_dip slip_mag c_mag (m, m/yr)
# m_phys is the prescribed scalar amplitude in m/yr (= amp on locked vertices, 0 on creeping)
outFileName = 'slip_true_cf_' + meshname + slip_str_gt + '.txt'
print(outFileName)
slip_cf_raw = np.loadtxt(datadir + resultpath + outFileName, comments='#')
mtrue_s = pd.DataFrame({
    's_strike': slip_cf_raw[:, 4],   # m/yr (along-fault projected)
    's_dip':    slip_cf_raw[:, 5],   # m/yr
    'mag':      slip_cf_raw[:, 3],   # m_phys, m/yr
})
print('Raw s_strike range (m/yr):', mtrue_s['s_strike'].min(), mtrue_s['s_strike'].max())
print('Raw s_dip range (m/yr):', mtrue_s['s_dip'].min(), mtrue_s['s_dip'].max())
print('Raw m_phys range (m/yr):', mtrue_s['mag'].min(), mtrue_s['mag'].max())

# Normalize to 0..1 (plotting code multiplies by amp*m2mm to get mm where needed)
if type == 'locking':
    cols_to_convert = ['s_strike', 's_dip', 'mag']
    mtrue_s[cols_to_convert] = mtrue_s[cols_to_convert] / amp
print('Normalized mag (locking ratio) range:', mtrue_s['mag'].min(), mtrue_s['mag'].max())


# ---- notebook cell 8
col2plt = 'mag'

# ---- notebook cell 10
# coordinate rotation function
def rot_xy(x, y, rot):
    cos_rot = np.cos(np.radians(rot))
    sin_rot = np.sin(np.radians(rot))
    x_rot = x * cos_rot + y * sin_rot
    y_rot = -x * sin_rot + y * cos_rot
    return x_rot, y_rot


# ── Ground-truth moment for cf scheme: moment_true_cf_*.txt ──────────────────
def read_gt_moment(datadir, resultpath, meshname, slip_str_gt, struc_str_for):
    outFileName = 'moment_true_cf_' + meshname + slip_str_gt + struc_str_for + '.txt'
    print(outFileName)
    mom_true = pd.read_csv(datadir + resultpath + outFileName, sep=r'\s+',
                           names=['moment', 'mw', 'potency'])
    return mom_true


# ── Ground-truth station displacement: d_obs_cf_*.txt (per mu model) ────────
def read_gt_disp(df, datadir, resultpath, meshname, slip_str_gt, struc_str_for):
    outFileName = 'd_obs_cf_' + meshname + slip_str_gt + struc_str_for + '.txt'
    print(outFileName)
    u_true = pd.read_csv(datadir + resultpath + outFileName, sep=r'\s+',
                         names=['x', 'y', 'z', 'ux', 'uy', 'uz'])
    u_true['lon'], u_true['lat'] = df['lon'], df['lat']
    u_true['ux'], u_true['uy'] = rot_xy(u_true['ux'], u_true['uy'], -rot)
    u_true['mag']   = np.sqrt(u_true['ux']**2 + u_true['uy']**2 + u_true['uz']**2)
    u_true['mag_h'] = np.sqrt(u_true['ux']**2 + u_true['uy']**2)
    u_true['mag_v'] = u_true['uz'].abs()
    return u_true


def read_station_grid(datadir, resultpath, meshname, grid_spacing_deg=None):
    if grid_spacing_deg is None:
        outFileName = 'dense_grid_coordinates_' + meshname + '.txt'
    else:
        outFileName = f"dense_grid_coordinates_{meshname}_{grid_spacing_deg}.txt"
    print(outFileName)
    sta_grid = pd.read_csv(datadir + resultpath + outFileName, sep=r'\s+',
                           names=['lon', 'lat', 'x', 'y', 'z'])
    cols_to_convert = ['x', 'y', 'z']
    sta_grid[cols_to_convert] = sta_grid[cols_to_convert] * km2m
    return sta_grid


# ── Ground-truth grid displacement: d_obs_grid_cf_*.txt ──────────────────────
# NOTE: grid_spacing is concatenated to filename WITHOUT separator (matches cf scripts)
def read_gt_disp_grid(sta_grid, datadir, resultpath, meshname, slip_str_gt,
                      struc_str_for, grid_spacing_deg=None):
    if grid_spacing_deg is None:
        outFileName = 'd_obs_grid_cf_' + meshname + slip_str_gt + struc_str_for + '.txt'
    else:
        outFileName = ('d_obs_grid_cf_' + meshname + slip_str_gt + struc_str_for
                       + str(grid_spacing_deg) + '.txt')
    print(outFileName)
    u_true = pd.read_csv(datadir + resultpath + outFileName, sep=r'\s+',
                         names=['x', 'y', 'z', 'ux', 'uy', 'uz'])
    u_true['lon'], u_true['lat'] = sta_grid['lon'], sta_grid['lat']
    u_true['ux'], u_true['uy'] = rot_xy(u_true['ux'], u_true['uy'], -rot)
    u_true['mag']   = np.sqrt(u_true['ux']**2 + u_true['uy']**2 + u_true['uz']**2)
    u_true['mag_h'] = np.sqrt(u_true['ux']**2 + u_true['uy']**2)
    u_true['mag_v'] = u_true['uz'].abs()
    return u_true


def build_diff_disp(u_1, u_2):
    u_diff = u_1.copy()
    u_diff['ux']    = u_2['ux']    - u_1['ux']
    u_diff['uy']    = u_2['uy']    - u_1['uy']
    u_diff['uz']    = u_2['uz']    - u_1['uz']
    u_diff['mag']   = u_2['mag']   - u_1['mag']
    u_diff['mag_h'] = u_2['mag_h'] - u_1['mag_h']
    u_diff['mag_v'] = u_2['mag_v'] - u_1['mag_v']
    return u_diff


def build_disp_vector(u_true, scaleunit, error_e=None, error_n=None, error_v=None):
    df_obs_h_data = {
        "x": u_true['lon'], "y": u_true['lat'],
        "east_velocity":  u_true['ux']*scaleunit,
        "north_velocity": u_true['uy']*scaleunit,
    }
    if error_e is not None and error_n is not None:
        df_obs_h_data["east_sigma"]     = error_e*scaleunit
        df_obs_h_data["north_sigma"]    = error_n*scaleunit
        df_obs_h_data["correlation_EN"] = 0.0
    df_obs_h = pd.DataFrame(data=df_obs_h_data)

    df_obs_v_data = {
        "x": u_true['lon'], "y": u_true['lat'],
        "east_velocity":  0.0,
        "north_velocity": u_true['uz']*scaleunit,
    }
    if error_v is not None:
        df_obs_v_data["east_sigma"]     = error_v*scaleunit
        df_obs_v_data["north_sigma"]    = error_v*scaleunit
        df_obs_v_data["correlation_EN"] = 0.0
    df_obs_v = pd.DataFrame(data=df_obs_v_data)
    return df_obs_h, df_obs_v


def build_disp_vector_grid(u_true, scaleunit, inc):
    unique_lons = u_true['lon'].unique()
    unique_lats = u_true['lat'].unique()
    n_lon = len(unique_lons); n_lat = len(unique_lats)
    print(f"Detected grid: {n_lat} x {n_lon}")
    ux_2d = u_true['ux'].to_numpy().reshape(n_lat, n_lon)
    uy_2d = u_true['uy'].to_numpy().reshape(n_lat, n_lon)
    lon_2d = u_true['lon'].to_numpy().reshape(n_lat, n_lon)
    lat_2d = u_true['lat'].to_numpy().reshape(n_lat, n_lon)
    ux_sub = ux_2d[::inc, ::inc]; uy_sub = uy_2d[::inc, ::inc]
    lon_sub = lon_2d[::inc, ::inc]; lat_sub = lat_2d[::inc, ::inc]
    ux = ux_sub.flatten(); uy = uy_sub.flatten()
    angle = np.degrees(np.arctan2(uy, ux))
    length = np.hypot(ux, uy)
    print(f"Downsampled to: {ux_sub.shape[0]} x {ux_sub.shape[1]} = {len(ux)} points")
    df_obs_h_velo = pd.DataFrame(data={
        "x": lon_sub.flatten(), "y": lat_sub.flatten(),
        "east_velocity":  ux * scaleunit,
        "north_velocity": uy * scaleunit,
    })
    df_obs_h_plot = pd.DataFrame({
        'x': lon_sub.flatten(), 'y': lat_sub.flatten(),
        'angle': angle, 'length': length * scaleunit,
    })
    return df_obs_h_velo, df_obs_h_plot


# ---- notebook cell 11
# read in the observation disp. for various structure models, HOMgeneous model
u_true_hom = read_gt_disp(df, datadir, resultpath, meshname, slip_str_gt, homo_str)
# build observation disp. vectors for various structure models, HOMgeneous model
df_obs_h_hom, df_obs_v_hom = build_disp_vector(u_true_hom, m2mm, error_e, error_n, error_v)
# read in the ground-turth moment, mag, and potency, HOMgeneous model
mom_true_hom = read_gt_moment(datadir, resultpath, meshname, slip_str_gt, homo_str)

# Slab/Wedge model
u_true_sw = read_gt_disp(df, datadir, resultpath, meshname, slip_str_gt, sw_str)
df_obs_h_sw, df_obs_v_sw = build_disp_vector(u_true_sw, m2mm, error_e, error_n, error_v)
mom_true_sw = read_gt_moment(datadir, resultpath, meshname, slip_str_gt, sw_str)
# build disp difference between various structure models and homogeneous
u_true_swdiff = build_diff_disp(u_true_hom, u_true_sw)
# build differential observation disp. vectors for various structure models wrt homogeneous
df_obs_h_swdiff, df_obs_v_swdiff = build_disp_vector(u_true_swdiff, m2mm, error_e, error_n, error_v)

### OLD, 3D DeShon model, value multiplied by 4, relative to a reference
# NEW as of 03/05/2026, 3D DeShon model, value multiplied by 2.5, relative to a reference 1D 
u_true_3d = read_gt_disp(df, datadir, resultpath, meshname, slip_str_gt, het3d_str)
df_obs_h_3d, df_obs_v_3d = build_disp_vector(u_true_3d, m2mm, error_e, error_n, error_v)
mom_true_3d = read_gt_moment(datadir, resultpath, meshname, slip_str_gt, het3d_str)

u_true_3ddiff = build_diff_disp(u_true_hom, u_true_3d)
df_obs_h_3ddiff, df_obs_v_3ddiff = build_disp_vector(u_true_3ddiff, m2mm, error_e, error_n, error_v)

# # unamplified, original 3D DeShon model
# u_true_3d_ori = read_gt_disp(df, datadir, resultpath, meshname, slip_str_gt, het3d_str_ori)
# df_obs_h_3d_ori, df_obs_v_3d_ori = build_disp_vector(u_true_3d_ori, m2mm, error_e, error_n, error_v)
# mom_true_3d_ori = read_gt_moment(datadir, resultpath, meshname, slip_str_gt, het3d_str_ori)
# u_true_3ddiff_ori = build_diff_disp(u_true_hom, u_true_3d_ori)
# df_obs_h_3ddiff_ori, df_obs_v_3ddiff_ori = build_disp_vector(u_true_3ddiff_ori, m2mm, error_e, error_n, error_v)

# ---- notebook cell 13
def station_grid(regiongrid, grid_spacing_deg, depth_levels):
    lon_min, lon_max = regiongrid[0], regiongrid[1]  # degrees longitude
    lat_min, lat_max = regiongrid[2], regiongrid[3]    # degrees latitude

    # Create regular lat/lon meshgrid
    lon_grid = np.arange(lon_min, lon_max + grid_spacing_deg, grid_spacing_deg)
    lat_grid = np.arange(lat_min, lat_max + grid_spacing_deg, grid_spacing_deg)
    LON_GRID, LAT_GRID = np.meshgrid(lon_grid, lat_grid)

    # Flatten for processing
    lon_2d = LON_GRID.flatten()
    lat_2d = LAT_GRID.flatten()

    # Convert 2D grid to relative coordinates
    x_rot_2d, y_rot_2d = utp.LL2ckmd(lon_2d, lat_2d, lon0, lat0, rot)
    x_2d = (x_rot_2d - x0) / 1e3  # convert to km
    y_2d = (y_rot_2d - y0) / 1e3

    # Replicate the 2D grid for each depth level
    n_2d = len(x_2d)
    n_depths = len(depth_levels)
    n_total = n_2d * n_depths

    lon_dense = np.tile(lon_2d, n_depths)
    lat_dense = np.tile(lat_2d, n_depths)
    x_dense = np.tile(x_2d, n_depths)
    y_dense = np.tile(y_2d, n_depths)
    z_dense = np.repeat(depth_levels, n_2d)  # repeat each depth n_2d times

    # Create dense grid dataframe
    sta_grid = pd.DataFrame({
        'lon': lon_dense,
        'lat': lat_dense,
        'x': x_dense,
        'y': y_dense,
        'z': z_dense
    })

    return sta_grid

# Define regular lat/lon grid covering study area
# regiongrid=[-88, -83, 7.5, 12.5] 
# regiongrid=[-88, -83, 7.4, 12.6] 
regiongrid=[-87, -84, 8.6, 11.6]

# lon_min, lon_max = region[0], region[1]  # degrees longitude
# lat_min, lat_max = region[2], region[3]    # degrees latitude

# Grid resolution - adjust as needed for your visualization requirements
grid_spacing_deg = 0.01  # ~2 km spacing at this latitude
# grid_spacing_deg = 0.1  # ~20 km spacing at this latitude

# Define depth levels (0 to -80 km with 10 km increment)
# depth_levels = np.arange(0, -80 - 10, -10)  # [0, -10, -20, ..., -80]
depth_levels = [0]
print(f"Depth levels: {depth_levels} km")

# define the station_grid directly in case of inconsistency
sta_grid = station_grid(regiongrid, grid_spacing_deg, depth_levels)    
print(sta_grid.head())

## read the synthetic ground disp. at regular grid points 
# read the locations of the dense grid 
# sta_grid = read_station_grid(datadir, resultpath, meshname)


# ---- notebook cell 14
# read disp at each grid point
u_true_hom_grid = read_gt_disp_grid(sta_grid, datadir, resultpath, meshname, slip_str_gt, homo_str, grid_spacing_deg)
print(u_true_hom_grid.head())
print(u_true_hom_grid.shape)
print(u_true_hom_grid['uz'].min()*m2mm, u_true_hom_grid['uz'].max()*m2mm )
print(u_true_hom_grid['mag_h'].min()*m2mm, u_true_hom_grid['mag_h'].max()*m2mm )

# build observation disp. vectors at each grid point, downsampled
inc = 20    #increment, or downsample rate
df_obs_h_hom_grid, _ = build_disp_vector_grid(u_true_hom_grid, m2mm, inc)
# print(df_obs_h_hom_grid[:5])


# ---- notebook cell 16
# Slab/Wedge model
u_true_sw_grid = read_gt_disp_grid(sta_grid, datadir, resultpath, meshname, slip_str_gt, sw_str, grid_spacing_deg)
df_obs_h_sw_grid, _ = build_disp_vector_grid(u_true_sw_grid, m2mm, inc)
u_true_swdiff_grid = build_diff_disp(u_true_hom_grid, u_true_sw_grid)
print(u_true_swdiff_grid.head())
df_obs_h_swdiff_grid, _ = build_disp_vector_grid(u_true_swdiff_grid, m2mm, inc)

### OLD, 3D DeShon model, value multiplied by 4, relative to a reference
# NEW as of 03/05/2026, 3D DeShon model, value multiplied by 2.5, relative to a reference 1D 
u_true_3d_grid = read_gt_disp_grid(sta_grid, datadir, resultpath, meshname, slip_str_gt, het3d_str, grid_spacing_deg)
df_obs_h_3d_grid, _ = build_disp_vector_grid(u_true_3d_grid, m2mm, inc)
u_true_3ddiff_grid = build_diff_disp(u_true_hom_grid, u_true_3d_grid)
df_obs_h_3ddiff_grid, _ = build_disp_vector_grid(u_true_3ddiff_grid, m2mm, inc)

# # unamplified, original 3D DeShon model
# u_true_3d_grid_ori = read_gt_disp_grid(sta_grid, datadir, resultpath, meshname, slip_str_gt, het3d_str_ori, grid_spacing_deg)
# df_obs_h_3d_grid_ori, _ = build_disp_vector_grid(u_true_3d_grid_ori, m2mm, inc)
# u_true_3ddiff_grid_ori = build_diff_disp(u_true_hom_grid, u_true_3d_grid_ori)
# df_obs_h_3ddiff_grid_ori, _ = build_disp_vector_grid(u_true_3ddiff_grid_ori, m2mm, inc)


# ---- new: forward displacements for S and 3D and their difference (3D - S), same style as Figure 3 (b)-(d)
# 3D - S, same sign convention as build_diff_disp (second argument minus first)
u_true_3dsw_grid = build_diff_disp(u_true_sw_grid, u_true_3d_grid)
df_obs_h_3dsw_grid, _ = build_disp_vector_grid(u_true_3dsw_grid, m2mm, inc)

colormap = "roma"
title_str_prefix = "Synthetic displacement (@%1%u@%%); "
color_label = "Vertical displacement (@%1%u@%%@-z@-)"
title_str_prefix_diff = "Displacement difference (@~D@~@%1%u@%%); "
color_label_diff = "Vertical displacement difference (@~D@~@%1%u@%%@-z@-)"

# One panel: vertical displacement as background color, horizontal displacement as vectors. The body is the panel code of
# plot_true_slip_disp_grid_summary (Figure 3b for u, Figure 3c-d for the differences); the only parameters are the title,
# the color range, the vector scale and the colorbar annotation interval ("af" for all panels: GMT automatic annotation, which gives -20, 0, 20 mm with ticks every 10 mm for u as in Figure 3b of the submitted manuscript).
def plot_disp_grid_panel(fig, region, df_obs_h_grid, u_true_grid, title_str, panel_label, color_label, colormap,
                         scale_vec_panel, maxdisp, cbar_frame):
    fig.basemap(region=region, projection="M?", frame=["a1f0.2", f"+t{title_str}"])
    # use the vertical displacement as background color
    griduv = pygmt.xyz2grd(x=u_true_grid['lon'], y=u_true_grid['lat'], z=u_true_grid['uz']*m2mm, region=region, spacing=(0.01, 0.01)) # no smoothing
    step = maxdisp/10
    pygmt.makecpt(cmap=colormap, series=[-maxdisp, maxdisp, step], background=True, reverse=False)
    fig.grdimage(region=region, projection="M?", grid=griduv, cmap=True, nan_transparent=True, interpolation="l")
    with pygmt.config(FONT_ANNOT_PRIMARY="8p"):
        fig.colorbar(frame=[cbar_frame, f"x+l{color_label}", "y+l(mm)"], position="JBC+h+o0/0.5c")

    fig.coast(borders=None, shorelines="0.1p,black", area_thresh=20)
    grid = pygmt.xyz2grd(x=df_plate['lon'], y=df_plate['lat'], z=df_plate['z'], region=region, spacing=(0.05, 0.05)) # no smoothing
    fig.grdcontour(grid=grid, levels=5, limit="-100/-5", annotation="20+f8p", pen="0.5p,darkgray")
    fig.plot(x=trench['lon'], y=trench['lat'], pen="1p,dimgray", style="f0.4i/0.05i+l+t", fill="dimgray")

    #plot the horizontal displacement vectors over the grid, error-free
    fig.velo(data=df_obs_h_grid, pen="0.5p,black", spec="e"+str(0.5/scale_vec_panel)+"/0.39",
             vector="0.1c+a45+p0.1p,black+ea+gwhite+h0")
    #plot legends
    fig.plot(x=region[0]+0.3, y=region[-2]+0.2, style="r1/0.6", fill="white", pen="0.1p,black", transparency=30, )
    lgd = pd.DataFrame(data={"x": region[0]+0.15, "y": region[-2]+0.3, "east_velocity": [1], "north_velocity": [0]})
    fig.velo(data=lgd, pen="0.5p,black", spec="e0.5/0.39", vector="0.1c+a45+p0.1p,black+ea+gwhite+h0")
    fig.text(text=str(int(scale_vec_panel))+" mm", x=region[0]+0.1, y=region[-2]+0.15, font="6p,Helvetica,black", justify="ML")

    #plot panel label
    fig.text(text=panel_label, x=region[1]-0.15, y=region[-2]+0.2, font="9p,Helvetica-Bold,black", justify="CM")


# Figure 3 settings for slipmodel 2: u color range +-35 mm (annotation every 10 mm) and 50 mm vectors; differences +-5 mm and 8 mm vectors
UVMAX, UVMAX_DIFF, SCALE_VEC, SCALE_VEC_DIFF = 35, 5, 50, 8

# Panel (a) of Figure 3 (prescribed back-slip model), body copied from plot_true_slip_disp_grid_summary of
# plt_syn_slip_az_consistfwd_nicoyaCK_locking.ipynb (cell 20) without changes.
def plot_slip_panel_fig3(fig, region):
    slipsybsz = "c0.11c"
    colormap = "viridis"
    mu_model_labels = ["Prescribed slip (@%1%s@%%) model", "H", "S - H", "3D - H"]
    panel_labels = ["(a)", "(b)", "(c)", "(d)"]
    mtrue_s_, col2plt_ = mtrue_s, col2plt
    fig.basemap(region=region, projection="M?", frame=["a1f0.2", f"+t{mu_model_labels[0]}"])
    maxslip = mtrue_s[col2plt].max()
    maxslip = 1*amp*m2mm
    step = maxslip/10
    pygmt.makecpt(cmap=colormap, series=[0, maxslip, step], background=True, reverse=True)
    order = mtrue_s[col2plt].argsort()
    fig.plot(x=loc_f["lon"].iloc[order], y=loc_f["lat"].iloc[order], style=slipsybsz, fill=mtrue_s[col2plt].iloc[order]*amp*m2mm, cmap=True)
    # fig.plot(x=loc_f['lon'], y=loc_f['lat'], style=slipsybsz, fill=mtrue_s[col2plt]*amp*m2mm, cmap=True)   # no smoothing or interpolation
    # fig.plot(x=loc_f['lon'], y=loc_f['lat'], style=slipsybsz, fill=mtrue_s[col2plt]*m2mm, cmap=True)   # no smoothing or interpolation

    scale_lon, scale_lat = region[1]-0.4, region[-1]-0.2
    mapscale_str = "g" + str(scale_lon) + "/" + str(scale_lat) + "c" + str(scale_lat) + "+w50k"
    fig.coast(borders=None, shorelines="0.25p,black", area_thresh=20, map_scale=mapscale_str)

    potency = mom_true_hom['potency'].to_numpy().item()
    fig.text(text="Potency:", x=region[0]+0.05, y=region[-1]-0.1, font="6p,Helvetica,black", justify="ML")
    fig.text(text=f"{potency:.3e} m@+3@+", x=region[0]+0.05, y=region[-1]-0.2, font="6p,Helvetica,black", justify="ML")

    # data_bmedian = pygmt.blockmedian(x=df_plate['lon'], y=df_plate['lat'], z=df_plate['z'], region=region, spacing=(0.025, 0.025))
    # grid = pygmt.surface(data=data_bmedian, region=region, spacing=(0.025, 0.025))
    grid = pygmt.xyz2grd(x=df_plate['lon'], y=df_plate['lat'], z=df_plate['z'], region=region, spacing=(0.05, 0.05)) # no smoothing
    fig.grdcontour(grid=grid, levels=5, limit="-100/-5", annotation="20+f8p", pen="0.5p,darkgray") 
    fig.plot(x=trench['lon'], y=trench['lat'], pen="1p,dimgray", style="f0.4i/0.075i+l+t", fill="dimgray")
    # fig.plot(x=volcano['lon'], y=volcano['lat'], style="t0.15c", fill="black", pen="0.25p,black")
    fig.plot(x=df['lon'], y=df['lat'], style="s0.15c", fill="dodgerblue", pen="0.25p,black")

    # fig.plot(x=loc_f['lon'], y=loc_f['lat'], style="c0.1c", fill=mtrue_s[col2plt], cmap=True)
    with pygmt.config(FONT_ANNOT_PRIMARY="8p"):
        # fig.colorbar(frame=["af", "x+lSlip mag.", "y+l(mm)"])
        # fig.colorbar(frame=["af", "x+l@%1%s@%% magnitude", "y+l(mm)"], position="JBC+h+o0/0.5c")
        fig.colorbar(frame=[f"a{step}f{step}", "x+lSlip (@%1%s@%%) magnitude", "y+l(mm)"], position="JBC+h+o0/0.5c")

    #plot legends
    fig.plot(x=region[0]+0.3, y=region[-2]+0.2, style="r1/0.6", fill="white", pen="0.1p,black", transparency=30, )
    fig.plot(x=region[0]+0.3, y=region[-2]+0.3, style="s0.15c", fill="dodgerblue", pen="0.25p,black")
    fig.text(text="Stations", x=region[0]+0.1, y=region[-2]+0.15, font="6p,Helvetica,black", justify="ML")

    # Legend: net plate-motion vector V_plate at azimuth_deg (CW from N).
    # Drawn with the SAME scale and arrow style as the slip vectors above so
    # users can compare slip magnitude/orientation against the plate convergence.
    az_rad = np.deg2rad(slip_azimuth_deg)

    lgd = pd.DataFrame({
        'x': [region[0]+0.5], 'y': [region[-2]+0.35],
        'east_velocity':  [amp * np.sin(az_rad)],
        'north_velocity': [amp * np.cos(az_rad)],
    })
    fig.velo(data=lgd, pen="2p,black", spec=f"e{0.75/amp}/0",
            vector="0.25c+a45+p1p,black+ea+gblack+h0")
    fig.text(text=f"V@-plate@-=",
            x=region[0]+0.3, y=region[-2]+0.65,
            font="6p,Helvetica,black", justify="MC")
    fig.text(text=f"{amp * m2mm:.0f} mm/yr",
            x=region[0]+0.3, y=region[-2]+0.5,
            font="6p,Helvetica,black", justify="MC")

    #plot panel label
    fig.text(text=panel_labels[0], x=region[1]-0.15, y=region[-2]+0.2, font="9p,Helvetica-Bold,black", justify="CM", 
            #  pen="0.5p,black"
             )



# panels of the new figure: (a) S, (b) 3D, (c) 3D - S; same panel code, color ranges, vector scales and colorbar annotation as Figure 3b-d
PANELS_S_3D = [
    (df_obs_h_sw_grid,   u_true_sw_grid,   title_str_prefix + "S",                "(a)", color_label,      SCALE_VEC,      UVMAX,      "af"),
    (df_obs_h_3d_grid,   u_true_3d_grid,   title_str_prefix + "3D",               "(b)", color_label,      SCALE_VEC,      UVMAX,      "af"),
    (df_obs_h_3dsw_grid, u_true_3dsw_grid, title_str_prefix_diff + "3D - S",      "(c)", color_label_diff, SCALE_VEC_DIFF, UVMAX_DIFF, "af"),
]

def plot_forward_disp_S_3D_summary(region, panels=PANELS_S_3D, figname=None, flag_savefig=False):
    # 1 x 3 row with the same panel size as in Figure 3 (map frame 4.80 cm wide; the width 15.22 cm was found by measuring the frame
    # in the rasterized PDF: 14.0 cm gives 4.73 cm), same margins and config
    fig = pygmt.Figure()
    with fig.subplot(nrows=1, ncols=3, figsize=("15.22c", "6.4c"), autolabel=False, frame=["a1f0.2", "WSne"],
                    margins=["0.1c", "0.2c"],sharey=True):

        pygmt.config(MAP_FRAME_TYPE="plain", FONT_TITLE="8p,Helvetica-Bold,black", MAP_TITLE_OFFSET="-0.15c", MAP_SCALE_HEIGHT="3p",
                    FONT_ANNOT_PRIMARY="5p", FONT_ANNOT_SECONDARY="10p")

        for icol, (df_obs, u, title, label, clabel, svec, vmax, cframe) in enumerate(panels):
            with fig.set_panel(panel=[0, icol]):
                plot_disp_grid_panel(fig, region, df_obs, u, title, label, clabel, colormap, svec, vmax, cframe)

    if figname is None:
        figname = "r17_" + meshname + inv_scheme + "_slip" + str(slipmodel) + "_ref1D_forward_S_3D_diff.pdf"
    if flag_savefig:
        fig.savefig(figpath + figname)
        fig.savefig(figpath + figname.replace(".pdf", ".png"), dpi=300)
        print(figpath + figname)


# Figure 3 itself (2 x 2, panel (a) = prescribed slip) redrawn with the same panel functions; used only by r17_verify_fig3.py
def plot_fig3_layout_check(region, panels, figname, flag_savefig=False):
    fig = pygmt.Figure()
    with fig.subplot(nrows=2, ncols=2, figsize=("10c", "12.8c"), autolabel=False, frame=["a1f0.2", "WSne"],
                    margins=["0.1c", "0.2c"],sharey=True):

        pygmt.config(MAP_FRAME_TYPE="plain", FONT_TITLE="8p,Helvetica-Bold,black", MAP_TITLE_OFFSET="-0.15c", MAP_SCALE_HEIGHT="3p",
                    FONT_ANNOT_PRIMARY="5p", FONT_ANNOT_SECONDARY="10p")

        with fig.set_panel(panel=[0, 0]):
            plot_slip_panel_fig3(fig, region)

        for (irow, icol), (df_obs, u, title, label, clabel, svec, vmax, cframe) in zip([(0, 1), (1, 0), (1, 1)], panels):
            with fig.set_panel(panel=[irow, icol]):
                plot_disp_grid_panel(fig, region, df_obs, u, title, label, clabel, colormap, svec, vmax, cframe)

    if flag_savefig:
        fig.savefig(figpath + figname)
        print(figpath + figname)


if __name__ == "__main__":
    print('max horizontal (S):', u_true_sw_grid['mag_h'].max()*m2mm, ' (3D):', u_true_3d_grid['mag_h'].max()*m2mm, ' (H):', u_true_hom_grid['mag_h'].max()*m2mm)
    print('max |uz| (S):', u_true_sw_grid['uz'].abs().max()*m2mm, ' (3D):', u_true_3d_grid['uz'].abs().max()*m2mm, ' (3D-S):', u_true_3dsw_grid['uz'].abs().max()*m2mm, ' (H):', u_true_hom_grid['uz'].abs().max()*m2mm)
    print('max |horizontal vector diff| (3D-S):', np.hypot(u_true_3dsw_grid['ux'], u_true_3dsw_grid['uy']).max()*m2mm)
    plot_forward_disp_S_3D_summary(region1, flag_savefig=True)
