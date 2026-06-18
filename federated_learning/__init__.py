from .fed_local_sft import get_fed_local_sft_trainer, SCAFFOLD_Callback, get_fed_local_classification_trainer
from .fed_local_dpo import get_fed_local_dpo_trainer
from .fed_global import get_clients_this_round, global_aggregate
from .split_dataset import split_dataset, get_dataset_this_round
from .fed_utils import get_proxy_dict, get_auxiliary_dict, average_state_dicts, compute_metrics
from .attacks import label_poisoning_attacks, label_poisoning_attacks_in_text_generation
from .graph import (
    CompleteGraph,
    LollipopGraph,
    LineGraph,
    UnconnectedRegularLineGraph,
    FanGraph,
    TwoCastle,
    create_graph,
)
from .dec_agg import dec_aggregate
from .qat_utils import (
    FakeQuantizeLinear,
    SensitivityAnalyzer,
    DynamicBitAllocator,
    QuantizationCurriculum,
    apply_qat_to_model,
    remove_qat_from_model,
    update_qat_params,
    compute_model_quantization_noise,
)
# V3 modules are imported directly via federated_learning.qat_utils_v3
# to avoid name conflicts with V1 (apply_qat_to_model, FakeQuantizeLinear, etc.)
from .qat_utils_v3 import (
    OBA as OBA,
    BLUE as BLUE,
    LQC as LQC,
    ErrorTracker as ErrorTracker,
    ConvergenceLogger as ConvergenceLogger,
)
