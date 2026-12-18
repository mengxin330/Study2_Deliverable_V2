"""Study 2B models: the delay of a connection comes from its core pair.

Model A (``residual=False``): ``d_ij = D[core(i), core(j)]``, a 64x64 table.
Model B (``residual=True``):  ``d_ij = D[core(i), core(j)] + r_ij`` with a 2-bit
residual ``r_ij`` in 0..3 (``CorePairResidualRecdel``).

Same layer stack as ``SNN_synaptic_recurrent_delays`` (the Study 1 model), with the
recurrent delay site replaced.
"""
import torch
from spikingjelly.activation_based import layer

from delrec.networks_shd import (SNN, SNN_synaptic_recurrent_delays,
                                 modified_batchnorm, spike_registrator)

from .corepair_layer import CorePairRecdel, CorePairResidualRecdel


def make_model_class(assign, residual=False, residual_bits=2, n_cores=64):
    """Build an SNN class bound to one fixed placement.

    A closure rather than a global because the trainer instantiates the class from
    a name lookup and would otherwise need the placement passed through the config.
    """
    assign = torch.as_tensor(assign, dtype=torch.long)
    delay_cls = CorePairResidualRecdel if residual else CorePairRecdel
    if residual:
        cls_name = ("SNN_corepair_res" if residual_bits == 2
                    else f"SNN_corepair_res{residual_bits}bit")
    else:
        cls_name = "SNN_corepair"

    class SNN_corepair(SNN_synaptic_recurrent_delays):
        def __init__(self, config):
            SNN.__init__(self, config)
            self.config = config
            self.register_buffer("corepair_assign", assign.clone())
            layers = []
            dim_buffer = config.input_size
            for idx, layer_dim in enumerate(config.hidden_layers):
                layers.append(torch.nn.Linear(dim_buffer, layer_dim, bias=config.bias))
                dim_buffer = layer_dim
                if config.use_batch_norm:
                    layers.append(modified_batchnorm(layer_dim, step_mode='m'))
                if config.no_delay_in_first_layer and idx == 0:
                    layers.append(config.neuron_module(
                        tau=config.tau, decay_input=config.decay_input,
                        v_reset=config.v_reset, v_threshold=config.v_threshold,
                        surrogate_function=config.surrogate_function,
                        detach_reset=config.detach_reset, step_mode=config.step_mode,
                        backend=config.backend, store_v_seq=config.store_v_seq,
                    ))
                else:
                    if residual:
                        layers.append(delay_cls(config, layer_dim,
                                                config.neuron_module, assign=assign,
                                                residual_bits=residual_bits))
                    else:
                        layers.append(delay_cls(config, layer_dim,
                                                config.neuron_module, assign=assign))
                layers.append(spike_registrator())
                layers.append(layer.Dropout(config.feedforward_dropout_rate, step_mode='m'))
            layers.append(torch.nn.Linear(dim_buffer, config.output_size, bias=config.bias))
            layers.append(config.neuron_module(
                tau=config.tau, decay_input=config.decay_input,
                v_reset=config.v_reset, v_threshold=1e8,
                surrogate_function=config.surrogate_function,
                detach_reset=config.detach_reset, step_mode=config.step_mode,
                backend=config.backend, store_v_seq=config.store_v_seq,
            ))
            self.layers = torch.nn.Sequential(*layers)
            self.init_weights()

        def clamp_delays(self):
            for m in self.layers:
                if isinstance(m, CorePairRecdel):
                    m.clamp_recurrent_delays()

        def round_pos(self):
            with torch.no_grad():
                for m in self.layers:
                    if isinstance(m, CorePairRecdel):
                        m.clamp_recurrent_delays()

        def round_residuals(self, flag=True):
            for m in self.layers:
                if isinstance(m, CorePairResidualRecdel):
                    m.round_residual = flag

    SNN_corepair.__name__ = cls_name
    SNN_corepair.__qualname__ = cls_name
    return SNN_corepair
