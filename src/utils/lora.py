# Copy from https://github.com/Xuan-World/UniCombine
from typing import List, Any, Optional, Type

from peft.tuners.tuners_utils import BaseTunerLayer
from peft import LoraConfig


def module_active_adapters(module):
    if hasattr(module, 'active_adapters'):
        result = [i for i in module.active_adapters if i in module.scaling.keys()]
    else:
        result = []
    return result


class enable_lora:
    def __init__(self, lora_modules: List[BaseTunerLayer], enable_adapters: List) -> None:
        self.lora_modules: List[BaseTunerLayer] = lora_modules
        # [each for each in lora_modules if isinstance(each, BaseTunerLayer)]
        self.active_adapter_scales = [
            {
                active_adapter: lora_module.scaling[active_adapter]
                for active_adapter in module_active_adapters(lora_module)
            }
            for lora_module in self.lora_modules
        ]
        self.enable_adapters = enable_adapters

    def __enter__(self) -> None:
        for lora_module in self.lora_modules:
            for active_adapter in module_active_adapters(lora_module):
                if active_adapter not in self.enable_adapters:
                    lora_module.set_scale(active_adapter, 0)
                else:
                    lora_module.set_scale(active_adapter, 1)

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[Any],
    ) -> None:
        for i, lora_module in enumerate(self.lora_modules):
            for active_adapter in module_active_adapters(lora_module):
                lora_module.set_scale(active_adapter, self.active_adapter_scales[i][active_adapter])


def lora_modules_injection(
    transformer,
    lora_names: List[str] | str,
    target_modules: List[List[str]] | List[str],
    lora_rank: int = 16,
    init_method: str = "gaussian"
):
    if isinstance(lora_names, str):
        lora_names = [lora_names]
        target_modules = [target_modules]
    
    for adapter_name, adapter_modules in zip(lora_names, target_modules):
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=256 if lora_rank > 256 else 2 * lora_rank,
            init_lora_weights=init_method,
            target_modules=adapter_modules,
        )
        transformer.add_adapter(lora_config, adapter_name=adapter_name)
    
    return transformer