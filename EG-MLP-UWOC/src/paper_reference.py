"""Values REPORTED in Table I of Zedini et al. (2017) for the EG model fitted by EM.

These numbers are transcribed from the paper for comparison tables only.
They are never used as training labels, initial values or outputs of any
estimator in this project. They were obtained on the authors' measured data,
which differ from the simulated data used here, so comparisons against them are
indicative only.

Note: the salty 4.7 L/min row, as printed (beta = 0.0023, 2 significant digits),
gives E[I] = 0.991 and Eq. (4) sigma^2 = 0.123 instead of the printed 0.1450;
this is attributed to rounding in the printed table.
"""

PAPER_TABLE_I = [
    # water, BL, SI_meas, SI_EG, w, lambda, alpha, beta, MSE, R2
    ("salty", "0.0", 2.3407e-4, 2.3404e-4, 1.5540e-18, 0.9820, 4.2727e3, 2.3404e-4, 7.8872e-7, 0.9957),
    ("salty", "2.4", 0.0821, 0.1142, 0.2037, 0.5369, 1.5559e3, 7.1885e-4, 6.9256e-7, 0.9705),
    ("salty", "4.7", 0.1216, 0.1450, 0.2436, 0.4818, 501.9905, 0.0023, 4.9395e-7, 0.9317),
    ("salty", "7.1", 0.2917, 0.3372, 0.4876, 0.5612, 2.2911e3, 6.1870e-4, 1.4489e-6, 0.9484),
    ("salty", "16.5", 1.1847, 1.2456, 0.5740, 0.1853, 5.6545, 0.3710, 1.7021e-6, 0.9388),
    ("fresh", "0.0", 3.6039e-4, 3.6108e-4, 8.2201e-17, 0.9912, 2.7695e3, 3.6108e-4, 6.6882e-7, 0.9948),
    ("fresh", "2.4", 0.0798, 0.1157, 0.2069, 0.5560, 3.6140e3, 3.0876e-4, 9.6972e-7, 0.9944),
    ("fresh", "4.7", 0.1058, 0.1320, 0.2298, 0.5075, 2.0129e3, 5.6979e-4, 7.4577e-7, 0.9822),
    ("fresh", "7.1", 0.2963, 0.3380, 0.4866, 0.5549, 2.3951e3, 5.9365e-4, 1.4547e-6, 0.8843),
    ("fresh", "16.5", 1.1030, 1.1495, 0.5717, 0.1992, 6.7615, 0.3059, 1.8421e-6, 0.8969),
]

COLUMNS = ("water", "bubble_level", "si_measured", "si_eg", "w", "lambda", "alpha", "beta",
           "mse", "r2")


def paper_table() -> list[dict]:
    return [dict(zip(COLUMNS, row)) for row in PAPER_TABLE_I]


def paper_row(water: str, bubble_level: str) -> dict:
    for r in paper_table():
        if r["water"] == water and r["bubble_level"] == bubble_level:
            return r
    raise KeyError((water, bubble_level))
