"""
PWFS tutorial: same steps and parameters as ZWFS_tutorial.py, with the OOPAO Pyramid (OOPAO.Pyramid) instead of the ZWFS.


    1. create the Pyramid: its camera is noise-free by default
    2. calibrate (InteractionMatrix) with that noise-free camera -> exact interaction matrix
    3. set the real camera (wfs.cam properties) just before the AO loop
       (the Pyramid has no set_camera: its reference stays the noise-free one, and the dark is not subtracted)
    4. run the loop

Pipeline of one measurement (src**atm*tel*dm*wfs):
    wfs.raw_data      noise-free intensity on the detector [photons/px/frame]
    wfs.cam.frame     camera output [x QE x gain] + noise
    wfs.signal        slopes maps (postProcessing='slopesMaps': normalised by the mean flux of the 4 pupils) on the valid pixels

Backend: set OOPAO_BACKEND below (or in the run configuration) BEFORE OOPAO is imported:
    'cpu'  NumPy only | 'cuda' GPU (error if CuPy / no GPU) | 'auto' GPU if available (default)
"""
#
import os
os.environ.setdefault('OOPAO_BACKEND', 'auto')      # 'cpu', 'cuda' or 'auto'; must be set before the OOPAO imports
import matplotlib.pyplot as plt
import numpy as np
import sys
# project root (parent of vZWFS/), same as ZWFS_tutorial.py; OOPAO comes from pip
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo not in sys.path:
    sys.path.insert(0, repo)
from OOPAO.Source import Source
from OOPAO.Telescope import Telescope
from OOPAO.Atmosphere import Atmosphere
from OOPAO.Pyramid import Pyramid
from OOPAO.DeformableMirror import DeformableMirror
from OOPAO.calibration.compute_KL_modal_basis import compute_KL_basis
from OOPAO.calibration.InteractionMatrix import InteractionMatrix
from OOPAO.runtime import array_backend
import time


if sys.platform == 'win32' and 'ipykernel' not in sys.modules:
    plt.switch_backend('TkAgg')

print('OOPAO backend   :', os.environ['OOPAO_BACKEND'], '-> GPU' if array_backend()[1] else '-> CPU')

# ------------------------------------------------------------- telescope, atmosphere, DM (as ZWFS_tutorial.py)
src = Source(optBand='H', magnitude=0)

tel = Telescope(resolution=96,                     # 90 in ZWFS_tutorial.py: the Pyramid needs a multiple of 4
                diameter=8,
                samplingTime=1/400,
                centralObstruction=0)
src * tel


atm = Atmosphere(telescope=tel,
                 r0=1.2,
                 L0=30,
                 windSpeed=[0.88, 0.99, 2.79, 5.37, 4.25],
                 fractionalR0=[0.45, 0.1, 0.1, 0.25, 0.1],
                 windDirection=[0, 72, 144, 216, 288],
                 altitude=[0, 1000, 5000, 10000, 12000])
atm.initializeAtmosphere(telescope=tel)

dm = DeformableMirror(telescope=tel,
                      nSubap=16,
                      mechCoupling=0.35)

M2C_KL = compute_KL_basis(tel=tel, atm=atm, dm=dm)

# ------------------------------------------------------------- 1. the Pyramid (noise-free camera)
wfs = Pyramid(nSubap=16,                     # pixels across the pupil on the detector (tel.resolution/nSubap = 6)
              telescope=tel,
              modulation=3,                  # modulation radius [lambda/D]
              lightRatio=0.5,                # flux criterion for the valid pixels
              n_pix_separation=4,            # pixels between the 4 pupils
              n_pix_edge=2,                  # pixels around the pupils
              postProcessing='slopesMaps')   # normalised by the mean flux: insensitive to QE / gain


print('camera frames   :', wfs.cam.frame.shape)
print('signals         :', wfs.nSignal)
print('camera noise    :', wfs.cam.photonNoise, wfs.cam.readoutNoise, wfs.cam.darkCurrent)   # False 0 0

# ------------------------------------------------------------- 2. interaction matrix (noise-free)
calib = InteractionMatrix(ngs=src,
                          tel=tel,
                          dm=dm,
                          wfs=wfs,
                          M2C=M2C_KL,
                          stroke=10e-9,
                          nMeasurements=1,
                          noise='off',
                          single_pass = False,
                          display=True)
reconstructor = M2C_KL @ calib.M                            # signal -> DM commands

# ------------------------------------------------------------- 3. real camera, before the loop (same values as ZWFS_tutorial.py)

cam_param = {
    'quantization' : None,
    'FWC'          : None,
    'sensor'       : 'CCD',
    'QE'           : 0.8,
    'darkCurrent'  : 334,
    'readoutNoise' : 25,
    'photonNoise'  : True,
    'gain'         : 1
    }

wfs.cam.sensor          = cam_param['sensor']
wfs.cam.bits            = cam_param['quantization']
wfs.cam.FWC             = cam_param['FWC']
wfs.cam.QE              = cam_param['QE']
wfs.cam.integrationTime = tel.samplingTime            # needed by the dark current (defined per second)
wfs.cam.darkCurrent     = cam_param['darkCurrent']
wfs.cam.readoutNoise    = cam_param['readoutNoise']
wfs.cam.photonNoise     = cam_param['photonNoise']
wfs.cam.gain            = cam_param['gain']
print('camera noise    :', wfs.cam.photonNoise, wfs.cam.readoutNoise, wfs.cam.darkCurrent)


# ------------------------------------------------------------- 4. closed loop
n_loop = 1000
loop_gain = 0.4
residual = np.zeros(n_loop)
dm.coefs = 0

a = time.perf_counter()
for k in range(n_loop):
    atm.update()
    src**atm*tel*dm*wfs
    residual[k] = np.std(src.OPD[tel.pupil == 1])*1e9
    dm.coefs = dm.coefs - loop_gain*reconstructor@wfs.signal
    strehl = np.exp(-np.var(tel.src.phase[np.where(tel.pupil == 1)]))
    if k%100 == 0:
        print(strehl)


print('OOPAO backend   :', os.environ['OOPAO_BACKEND'], '-> GPU' if array_backend()[1] else '-> CPU')
print(f"time for loop: {time.perf_counter() - a}")

print(f'residual: {residual[0]:.0f} nm (first frame) -> {residual[-10:].mean():.0f} nm (last 10 frames)')
print('raw frame type  :', wfs.cam.frame.dtype, '| max', wfs.cam.frame.max())
errr
# -------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].imshow(wfs.cam.frame)
ax[0].set_title('camera frame')
ax[1].imshow(wfs.signal_2D)
ax[1].set_title('slopes maps (Sx | Sy)')
ax[2].plot(residual)
ax[2].set_title('residual [nm]'); ax[2].set_xlabel('loop iteration')
plt.show()
