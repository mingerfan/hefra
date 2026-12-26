"""Hardware-independent CKKS compilation on registered native MLIR."""

__all__ = ['BootstrapProfile', 'CryptoContext', 'NumericWarning', 'Planning', 'PlanningUnsat', 'PrimeCatalog', 'Profile', 'Stage1Error',
           'scale_bits', 'scale_from_bits', 'RangeRefinement',
           'DEFAULT_RECIPES', 'Recipe', 'RecipeRegistry', 'RecipeStep', 'CustomCall', 'CustomContract', 'CustomRegistry',
           'DEFAULT_CUSTOM_CALLS', 'EVKRequirement', 'NumericalTransfer', 'InputRule', 'OutputRule', 'RnsTemplate', 'SelfAddTemplate',
           'TemplateStep', 'TemplateType', 'fhe_expand_and_inline', 'fhe_level_and_scale_plan', 'verify_fhe_crypto_contract',
           'convert_fhe_to_rns', 'VerifiedNativeArtifact', 'serialize_stage1_artifact', 'verify_rns_artifact',
           'verify_stage1_artifact', 'compile_stage1', 'consume_qp_plaintexts']


def __getattr__(name):
    if name in __all__:
        from . import native
        return getattr(native, name)
    raise AttributeError(name)
