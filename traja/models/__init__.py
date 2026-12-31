try:
    from traja.models.generative_models.vae import MultiModelVAE
    from traja.models.generative_models.vaegan import MultiModelVAEGAN
    from traja.models.predictive_models.ae import MultiModelAE
    from traja.models.predictive_models.lstm import LSTM

    from .inference import *
    from .train import HybridTrainer
    from .utils import TimeDistributed, load, read_hyperparameters, save
except ImportError as error:
    # torch is optional, so report that it is missing only when a model is used
    _import_error = error

    def __getattr__(name):
        if name in {
            "Generator",
            "HybridTrainer",
            "LSTM",
            "MultiModelAE",
            "MultiModelVAE",
            "MultiModelVAEGAN",
            "Predictor",
            "TimeDistributed",
            "load",
            "read_hyperparameters",
            "save",
        }:
            raise ImportError(
                f"traja.models.{name} needs PyTorch. Install it with: pip install torch"
            ) from _import_error
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
