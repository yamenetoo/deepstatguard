"""DeepStatGuard: statistical auditing without automatic validity certification."""
from .audit import Auditor, AuditResult
from .adapters import TorchAdapter
from .statistics import holm, wilson, accuracy_precision_n
__version__='0.5.0'
__all__=['Auditor','AuditResult','TorchAdapter','holm','wilson','accuracy_precision_n']
from .adapters import KerasAdapter
from .advisor import ResearchAdvisor
from .evidence import risk_envelope,selective_risk,binomial_bounds
from .extended import classification_metrics,regression_metrics,probability_metrics
from .conformal import SplitConformalRegressor,SplitConformalClassifier
from .drift import numeric_drift
from .geometry import matrix_geometry,embedding_geometry,linear_cka
__all__ += ['KerasAdapter','ResearchAdvisor','risk_envelope','selective_risk','binomial_bounds','classification_metrics','regression_metrics','probability_metrics','SplitConformalRegressor','SplitConformalClassifier','numeric_drift','matrix_geometry','embedding_geometry','linear_cka']
from .design import test_size_for_risk,risk_certification_power,paired_bounded_loss_interval
__all__ += ['test_size_for_risk','risk_certification_power','paired_bounded_loss_interval']
from .reproducibility import environment,file_sha256
__all__ += ['environment','file_sha256']
from .monitoring import ProductionMonitor
__all__ += ['ProductionMonitor']
from .sequential import AnytimeMonitor, mixture_cs
from .shift import multivariate_shift, slo_summary
from .integrations import bigquery_frame, vertex_predictions, prometheus_text, write_prometheus
__all__ += ['AnytimeMonitor','mixture_cs','multivariate_shift','slo_summary','bigquery_frame','vertex_predictions','prometheus_text','write_prometheus']
from .subgroups import subgroup_risk
__all__ += ['subgroup_risk']
from .change import ChangeMonitor
from .advanced import e_bh, cluster_mean_interval, mmd_permutation_test
from .curvature import empirical_ntk, empirical_fisher, hessian_spectrum, torch_scalar_jacobian, jax_scalar_jacobian
__all__ += ['ChangeMonitor','e_bh','cluster_mean_interval','mmd_permutation_test','empirical_ntk','empirical_fisher','hessian_spectrum','torch_scalar_jacobian','jax_scalar_jacobian']
