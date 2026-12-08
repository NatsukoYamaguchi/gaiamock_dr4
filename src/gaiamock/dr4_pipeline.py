"""DR4 coverage, linear astrometric triage, and orbit fitting and production first-pass cuts."""
import numpy as np
from . import gaiamock as gm
from . import dr4_scan_angle, dr4_runner_up, dr4_rules

# Search-catalog (v1) fit: up to 3 outlying epochs clipped at 4 sigma. The
# "clip" mode refits on the kept epochs (see fit_orbital_solution_nonlinear);
# every later stage (chi2, uncertainties, scan-angle screen, runner-up) uses
# only those kept epochs. reject_outlier=True would instead be the drop-one
# objective, which ignores clip_sigma/max_clipped.
OPTIONS = dict(verbose=False, show_residuals=False, binned=True, ruwe_min=0.,
               skip_acceleration=True, reject_outlier='clip',
               clip_sigma=4.0, max_clipped=3,
               optimizer='periodogram_multistart_v2')
CHI2NU5 = 1.30

# Period-search floor. Catalog v1 searches from 10 d, or from 1 d for sources
# within 300 pc. The short-period extension is off by default
# (SHORT_PERIOD_SEARCH=False), so every source is searched from P_MIN.
# When enabled, "within 300 pc" is decided from the parallax of the
# five-parameter (triage) fit, the analogue of the catalog parallax, unless
# the caller supplies search_parallax_mas. The floor applies to the orbit
# fit, the runner-up search and the search-boundary veto alike.
P_MIN = 10.0
SHORT_PERIOD_SEARCH = False
SHORT_PERIOD_P_MIN = 1.0
SHORT_PERIOD_MAX_DIST_PC = 300.0


def period_search_floor(parallax_mas, short_period_search=None):
    """Lower edge of the period search (days) for a source with this parallax."""
    enabled = SHORT_PERIOD_SEARCH if short_period_search is None else bool(short_period_search)
    if enabled and parallax_mas is not None and np.isfinite(parallax_mas) \
            and parallax_mas > 1000.0/SHORT_PERIOD_MAX_DIST_PC:
        return SHORT_PERIOD_P_MIN
    return P_MIN


def run_dr4_pipeline(arrays, epoch_error_scale, *, source_id=None, c_funcs=None,
                     short_period_search=None, search_parallax_mas=None):
    """Run on (t_years, psi, parallax_factor, y_mas, formal_error_mas).

    Scale formal errors exactly once. Invalid input raises ValueError; numerical
    orbit-fit failures return status='fit_failed'. Skipped stages have orbit=None.
    Times must be sorted. First-pass selection is reported separately; rules A/B are reported separately; no BH selection is applied.
    short_period_search: None uses SHORT_PERIOD_SEARCH (default False); True
    searches from SHORT_PERIOD_P_MIN for sources within SHORT_PERIOD_MAX_DIST_PC.
    search_parallax_mas: parallax used for that distance test; default is the
    five-parameter (triage) fit parallax.
    """
    if len(arrays) != 5:
        raise ValueError('Expected five epoch arrays')
    t, psi, pf, y, formal = a = tuple(np.ascontiguousarray(x, dtype=float) for x in arrays)
    if any(x.ndim != 1 or not np.all(np.isfinite(x)) for x in a) or len({len(x) for x in a}) != 1:
        raise ValueError('Epoch arrays must be finite, one-dimensional and aligned')
    k = float(epoch_error_scale)
    if not np.isfinite(k) or k <= 0 or np.any(formal <= 0) or np.any(np.diff(t) < 0):
        raise ValueError('Require positive errors and scale, and sorted times')
    error = formal*k
    if not np.all(np.isfinite(error)):
        raise ValueError('Scaled errors must be finite')
    n = len(y)
    vis = int(np.count_nonzero(np.diff(t*365.25) > 4)+1) if n else 0
    covered = n >= 13 and vis >= 12
    out = dict(source_id=source_id, n_epochs=n, visibility_periods=vis,
               covered=covered, triage_pass=False, chi2_5=None, chi2nu5=None,
               triage_threshold=CHI2NU5, epoch_error_scale=k, orbit=None,
               rule_A=False, rule_B=False, selection_status='not_first_pass',
               runner_up=None, gap=None, runner_up_period=None, period_class=None,
               first_pass=False, first_pass_checks=None, scan_angle=dr4_scan_angle.defaults(),
               period_search_min_days=None, search_parallax_mas=None,
               status='no_accepted_epochs' if not n else 'insufficient_coverage')
    out['scan_angle']['scan_angle_status'] = 'not_first_pass'
    if not covered:
        return out
    X = np.column_stack([np.sin(psi),t*np.sin(psi),np.cos(psi),t*np.cos(psi),pf])/error[:,None]
    r = y/error
    mu, _, rank, _ = np.linalg.lstsq(X,r,rcond=None)
    r = r-X@mu
    chi = float(r@r)
    out.update(chi2_5=chi, chi2nu5=chi/(n-5), design_rank=int(rank),
               triage_pass=bool(chi/(n-5)>CHI2NU5), status='triage_rejected')
    if not out['triage_pass']:
        return out
    # mu = (ra offset, pmra, dec offset, pmdec, parallax) in mas (per yr).
    plx = float(mu[4]) if search_parallax_mas is None else float(search_parallax_mas)
    p_min = period_search_floor(plx, short_period_search)
    out.update(period_search_min_days=p_min, search_parallax_mas=plx)
    try:
        lib = c_funcs if c_funcs is not None else gm.read_in_C_functions()
        kw=dict(t_ast_yr=t,psi=psi,plx_factor=pf,ast_obs=y,ast_err=error,c_funcs=lib)
        res,keep=gm.fit_full_astrometric_cascade(**kw,**OPTIONS,P_min=p_min,return_mask=True)
        res,keep=np.asarray(res),np.asarray(keep,dtype=bool)
        if res.shape != (23,) or not np.all(np.isfinite(res[[0,2,4,6,8,10,12,14]])) or res[10]<=0:
            raise ValueError('Unexpected orbital fitter return')
        if keep.shape != t.shape:
            raise ValueError('Unexpected clipping mask')
        # Downstream stages see only the epochs kept by the clipping fit.
        out.update(n_clipped=int(np.count_nonzero(~keep)), clipped_epochs=np.flatnonzero(~keep))
        t,psi,pf,y,error=(x[keep] for x in (t,psi,pf,y,error))
        n=len(t)
        kw=dict(t_ast_yr=t,psi=psi,plx_factor=pf,ast_obs=y,ast_err=error,c_funcs=lib)
        chi,mu=gm.get_astrometric_chi2(**kw,P=res[10],phi_p=res[12],ecc=res[14],reject_outlier=False)
        theta=np.array([mu[0],mu[2],mu[4],mu[1],mu[3],res[10],res[14],res[12],mu[7],mu[5],mu[8],mu[6]])
        valid=bool(np.all(np.isfinite(res[[1,3,5,7,9,11,13,15,18]])) and np.all(res[[1,3,5,7,9,11,13,15,18]]>0))
        a0 = float(gm.get_Campbell_elements(*theta[8:12])[0])
        valid = bool(valid and np.isclose(a0, res[17], rtol=1e-7, atol=1e-9))
        out.update(status='orbital' if valid else 'orbital_uncertainty_invalid',
                   orbit=dict(res=res,parameters=theta,period_days=float(res[10]),
                              a0_mas=a0, sigma_a0_mas=float(res[18]),
                              parallax_fitted_mas=float(res[0]), sigma_parallax_mas=float(res[1]),
                              search_boundary=bool(res[10]<=p_min*1.0001 or res[10]>=9999 or res[14]>=.9899),
                              chi2_orbit=float(chi),
                              reduced_chi2_orbit=float(chi/(n-12)),uncertainty_valid=valid))
    except Exception as exc:
        out.update(status='fit_failed',error_type=type(exc).__name__,error=str(exc))
    if out['orbit'] is not None:
        checks = first_pass_checks(out['orbit'])
        out.update(first_pass_checks=checks, first_pass=bool(all(checks.values())))
        if out['first_pass']:
            out['scan_angle'] = dr4_scan_angle.evaluate(
                t, psi, pf, y, error, out['orbit']['parameters'], gm, lib,
                expected_chi2=out['orbit']['chi2_orbit'])
            try:
                ru = dr4_runner_up.runner_up(t, psi, pf, y, error, c_funcs=lib, P_min=p_min)
                gap, alternative = dr4_runner_up.gap_of(res[10], chi, ru[0], ru[3], ru[4], ru[7])
                out.update(runner_up=ru, gap=float(gap), runner_up_period=float(alternative),
                           period_class=int(dr4_rules.period_class(res[10], gap, alternative, res[11])))
                scan = out['scan_angle']
                if scan['scan_angle_tested']:
                    for label in ('A', 'B'):
                        out['rule_'+label] = bool(dr4_rules.passes(label, res[10],
                            scan['scan_angle_delta_bic'], scan['scan_angle_delta_bic_h3'],
                            gap, alternative, res[11]))
                    out['selection_status'] = 'evaluated'
                else:
                    out['selection_status'] = 'scan_angle_unavailable'
            except Exception as exc:
                out.update(selection_status='runner_up_failed', selection_error=type(exc).__name__+': '+str(exc))
    return out


def first_pass_checks(orbit):
    """Production stage-2 cuts, using fitted (uncorrected) parallax.

    Strict thresholds match run_pipeline.stage2. Invalid errors fail closed.
    The caller supplies the fitter's uncertainty-validity and boundary flags.
    """
    def significant(value, error):
        return bool(np.isfinite(value) and np.isfinite(error) and error > 0
                    and value / error > 5)
    return dict(
        a0_significance=significant(orbit['a0_mas'], orbit['sigma_a0_mas']),
        parallax_significance=significant(orbit['parallax_fitted_mas'], orbit['sigma_parallax_mas']),
        reduced_chi2=bool(np.isfinite(orbit['reduced_chi2_orbit']) and orbit['reduced_chi2_orbit'] < 1.5),
        uncertainty_valid=bool(orbit['uncertainty_valid']),
        away_from_search_boundary=not bool(orbit['search_boundary']),
    )


def fit_dr4_mock(source, *, source_id=None, c_funcs=None, short_period_search=None,
                 search_parallax_mas=None):
    """Run a DR4MockSource using formal errors and its recorded scale."""
    return run_dr4_pipeline(source.to_fitter_arrays(), source.metadata['epoch_error_scale'],
                            source_id=source_id,c_funcs=c_funcs,
                            short_period_search=short_period_search,
                            search_parallax_mas=search_parallax_mas)
