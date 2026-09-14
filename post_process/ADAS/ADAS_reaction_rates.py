import h5py
import numpy as np
from math import floor, log10
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "reaction_rates_DB"

scd_dir = DB_DIR / "scd_H.h5"
ccd_dir = DB_DIR / "ccd_H.h5"
plt_dir = DB_DIR / 'plt_H.h5'
acd_dir = DB_DIR / 'acd_H.h5'


def bicubic_interp(NTevars, CoefMat, NZ, logDensFine, logTeFine):
    # Function to carry out bicubic spline interpolation given that spline matrix already known.
    # courtesy to Naren V.

    # Variables assigned from array
    logNmin = NTevars[0]
    logNmax = NTevars[1]
    logNstep = NTevars[2]
    logTemin = NTevars[3]
    logTemax = NTevars[4]
    logTestep = NTevars[5]
    ND = NTevars[6]
    NTe = NTevars[7]

    # Regular grid
    logN = np.linspace(logNmin, logNmax, ND)
    logTe = np.linspace(logTemin, logTemax, NTe)

    # Array of reaction rates
    logQtot = np.zeros(NZ)
    iZmax = NZ
    if (logDensFine >= logNmin and logTeFine >= logTemin):
        for iZplot in range(0, iZmax):  # Loop over charge states
            # Closest location on regular grid
            iDens = min(int(floor((logDensFine-logN[0])/logNstep)), ND-2)
            t1 = (logDensFine - logN[iDens]) / (logN[iDens+1] - logN[iDens])
            t1vec = np.reshape(np.array([1, t1, t1**2, t1**3]), (1, 4))
            iTe = min(int(floor((logTeFine-logTe[0])/logTestep)), NTe-2)
            t2 = (logTeFine - logTe[iTe]) / (logTe[iTe+1] - logTe[iTe])
            t2vec = np.reshape(np.array([1, t2, t2**2, t2**3]), (4, 1))
            logQtot[iZplot] = np.matmul(t1vec, np.matmul(
                CoefMat[iZplot, iTe, iDens, :, :].T, t2vec)).item()  # Apply spl coeffs
            # logQtot[iZplot] = (t1vec @ CoefMat[iZplot, iTe, iDens, :, :] @ t2vec).item()

    else:
        logQtot.fill(-74)
    return logQtot


# courtesy to Naren V.
def read_db_file(fname):  # Reads ADAS .h5 file to get reaction rates.
    data = h5py.File(fname, 'r')
    CoefMat = np.array(data.get('SplinesCoef'))
    logNmin = np.array(data.get('logNMin'))
    logNstep = np.array(data.get('logNStep'))
    logTemin = np.array(data.get('logTeMin'))
    logTestep = np.array(data.get('logTeStep'))
    Nspl = np.array(data.get('nSplinesN'))
    Tespl = np.array(data.get('nSplinesTe'))
    logNmax = logNmin + Nspl*logNstep
    logTemax = logTemin + Tespl*logTestep
    ND = Nspl+1
    NTe = Tespl+1

    # Collecting stuff into an array for ease of use
    NTevars = [logNmin, logNmax, logNstep,
               logTemin, logTemax, logTestep, ND, NTe]
    return data, CoefMat, NTevars


def ionisation_reaction_rate(ne, Te):
    scd, scdCoefMat, scdvars = read_db_file(scd_dir)
    result = (10**bicubic_interp(scdvars, scdCoefMat,
                                 1, log10(ne), log10(Te))).item()
    return result


def ionisation_PLT(ne, Te):
    pwr_lt, pltCoefMat, pltvars = read_db_file(plt_dir)
    result = ((10**bicubic_interp(pltvars, pltCoefMat,
                                  1, log10(ne), log10(Te))) / (1.6 * 1.e-19)).item()
    return result


def ionisation_T_loss(ne, Te):
    return (ionisation_PLT(ne, Te) / ionisation_reaction_rate(ne, Te))


def CX_reaction_rate(ni, Ti):
    cxd, cxdCoefMat, cxdvars = read_db_file(ccd_dir)
    result = 10**bicubic_interp(cxdvars, cxdCoefMat,
                                1, log10(ni * 1e-6), log10(Ti)).item()
    return result


def rec_reaction_rate(ne, Te):
    acd, acdCoefMat, acdvars = read_db_file(acd_dir)
    result = 10**bicubic_interp(acdvars, acdCoefMat,
                                1, log10(ne * 1e-6), log10(Te)).item()
    return result
