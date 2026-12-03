# -*- coding: utf-8 -*-
"""
Parameter file of pwfs_env_test: a single-stage AO system with a pyramid WFS, in the style of
PAPYRIIS_2stage_CNN_RL/parameterFile_papyriis.py.

Where each group of values comes from:
    atmosphere              parameterFile_papyriis.py (unchanged)
    telescope, pupil        PAPYRUS calibration geometry: a 1.52 m pupil sampled on 76 pixels, padded to 80 pixels
                            (76 subapertures + 4 extra, as param['nSubaperture'] / param['nExtraSubaperture'])
    pyramid                 PAPYRUS (PAPYRUS/compute_papytwin.py with parameterFile_papyriis.py): modulation, light
                            ratio, pupil separation and edge, PSF centering, post-processing, pupil shifts
    camera                  PAPYRUS OCAM2K (PAPYRUS/parameter_files/OCAM2K.py)
    source, DM, loop rate   the OZIRIIS stage of PAPYRIIS (OOPAO_PAPYRIIS_env.py): H band, 11 x 11 ALPAO-like DM
                            with its mis-registration, 400 Hz, leak 0.95, 50 KL modes; a 2-frame loop delay as PAPYRUS
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPYRIIS = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'PAPYRIIS_2stage_CNN_RL')


def initializeParameterFile():
    param = dict()

    # param['windSpeed'            ] = np.array([4, 2, 5, 5, 2]).astype(np.float64)
    # param['windSpeed']             = np.array([0.58, 0.66, 1.86, 3.58, 2.83])  # V0 = 2 m/s -> tau0 = 10.9 ms
    # param['windSpeed']             = np.array([0.88, 0.99, 2.79, 5.37, 4.25])  # V0 = 3 m/s -> tau0 =  7.2 ms
    # param['windSpeed']             = np.array([1.17, 1.33, 3.72, 7.15, 5.67])  # V0 = 4 m/s -> tau0 =  5.4 ms
    # param['windSpeed']             = np.array([1.46, 1.66, 4.65, 8.94, 7.09])  # V0 = 5 m/s -> tau0 =  4.3 ms

    ###%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% ATMOSPHERE PROPERTIES %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    param['r0'                   ] = 0.07                                         # r0 in the visible [m]
    param['L0'                   ] = 30                                           # L0 [m]
    param['fractionnalR0'        ] = np.array([0.45, 0.1, 0.1, 0.25, 0.1]).astype(np.float64)
    param['windSpeed'            ] = np.array([1.17, 1.33, 3.72, 7.15, 5.67]).astype(np.float64)   # [m/s]
    param['windDirection'        ] = np.array([0, 72, 144, 216, 288]).astype(np.float64)           # [deg]
    param['altitude'             ] = np.array([0, 1000, 5000, 10000, 12000]).astype(np.float64)    # [m]
    param['t_boiling'            ] = np.array([0, 0, 0, 0, 0]).astype(np.float64)

    ###%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% TELESCOPE PROPERTIES %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    param['nSubaperture'         ] = 76                                           # pyramid subapertures across the pupil
    param['nExtraSubaperture'    ] = 4                                            # extra subapertures on the edges
    param['pupilDiameter'        ] = 1.52                                         # T152 pupil [m]
    param['diameter'             ] = param['pupilDiameter'] * (param['nSubaperture'] + param['nExtraSubaperture']) / param['nSubaperture']   # grid [m]
    param['ratio'                ] = 2 #NOTE: changing the pwfs sampling
    param['nPixelPerSubap'       ] = 1 
    param['resolution'           ] = (param['nSubaperture'] + param['nExtraSubaperture']) * param['nPixelPerSubap']   # 80
    param['centralObstruction'   ] = 0                                            # 0: calibration pupil (0.3 on sky)
    param['samplingTime'         ] = 1 / 400                                      # loop period [s]

    ###%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% SOURCE PROPERTIES %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    param['opticalBand'          ] = 'H'
    param['wavelength'           ] = 790e-09                                      # [m], overrides the band centre
    param['magnitude'            ] = 0

    ###%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% DM PROPERTIES %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    param['nSubapDM'             ] = 10                                           # 11 x 11 actuators, 97 valid
    param['nActuator'            ] = 11
    param['mechanicalCoupling'   ] = 0.35
    param['pitch'                ] = 0.11                                         # [m]
    param['dm_sign'              ] = -1e-5
    # param['misReg_path'          ] = os.path.join(PAPYRIIS, 'dm_second_stage_misreg_dict.npy')
    # param['M2C_path'             ] = os.path.join(PAPYRIIS, 'M2C_KL.npy')         # KL modes (97 x 87)

    ###%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% PWFS PROPERTIES (PAPYRUS) %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    param['pwfs_nSubap'          ] = (param['nSubaperture'] + param['nExtraSubaperture']) // param['ratio']   # 80
    param['modulation'           ] = 5                                            # [lambda/D]
    param['lightRatio'           ] = 0.1                                          # 0: every detector pixel is a signal
    param['n_pix_separation'     ] = 40 // param['ratio']
    param['n_pix_edge'           ] = 20 // param['ratio']
    param['psfCentering'         ] = True
    param['postProcessing'       ] = 'fullFrame'
    param['pwfs_pupils_shift_x'  ] = None #np.array([9.45287721, -7.76605308, -7.9417502, 7.22082509]).astype(np.float64)    # [px]
    param['pwfs_pupils_shift_y'  ] = None #np.array([-8.61289867, -9.49168905, 8.5352799, 9.4927028]).astype(np.float64)    # [px]

    ###%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% CAMERA  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    # param['cam'                  ] = dict(sensor       = 'CCD',
    #                                       bits         = 16,
    #                                       FWC          = 270000,                  # [e-]
    #                                       QE           = 0.92,
    #                                       darkCurrent  = 20,                      # [e-/px/s]
    #                                       readoutNoise = 180,                     # [e-/px]
    #                                       photonNoise  = True,
    #                                       gain         = 1)


    param['cam'                  ] = dict(sensor       = 'CCD',
                                              bits         = None,
                                              FWC          = None,                  # [e-]
                                              QE           = 1,
                                              darkCurrent  = 0,                      # [e-/px/s]
                                              readoutNoise = 0,                     # [e-/px]
                                              photonNoise  = False,
                                              gain         = 1)

    ###%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% CONTROL %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    param['nModes'               ] = 80                                           # KL modes controlled
    param['calib_stroke_nm'      ] = 10                                           # rms OPD of the median mode poked [nm]
    param['leak'                 ] = 0.99
    param['frame_delay'          ] = 2                                            # [frames] from the WFS measurement to the DM correction it gives (PAPYRUS: 2)
    param['seed'                 ] = 10

    return param
