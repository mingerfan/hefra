"""Chat Completions presets shared with the Arthas controller."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Provider:
    base_url: str
    api_key_env: str
    default_model: str
    max_tokens_field: str = "max_tokens"
    requires_key: bool = True


PROVIDERS = {
    "openai": Provider("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-6.2-sol", "max_completion_tokens"),
    "ark-openai": Provider("https://ark.cn-beijing.volces.com/api/v3", "ARK_API_KEY", "doubao-seed-2-1-pro-260628"),
    "deepseek": Provider("https://api.deepseek.com", "DEEPSEEK_API_KEY", "deepseek-v4-pro"),
    "moonshot": Provider("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY", "moonshot-v1-8k"),
    "dashscope": Provider("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY", "qwen-plus"),
    "zhipu": Provider("https://open.bigmodel.cn/api/paas/v4", "ZHIPUAI_API_KEY", "glm-5.3"),
    "siliconflow": Provider("https://api.siliconflow.cn/v1", "SILICONFLOW_API_KEY", "deepseek-ai/DeepSeek-V3"),
    "openrouter": Provider("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "deepseek/deepseek-chat"),
    "gemini": Provider("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "gemini-2.0-flash"),
    "ollama": Provider("http://localhost:11434/v1", "OLLAMA_API_KEY", "qwen2.5:7b", requires_key=False),
}


def get_provider(name):
    if name not in PROVIDERS:
        raise ValueError(f"unknown provider {name!r}, expected one of {', '.join(PROVIDERS)}")
    return PROVIDERS[name]
