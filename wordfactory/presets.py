"""Editable starter provider profiles; credentials remain in their normal backends."""
import copy

PROVIDERS={
 'codex-luna':{'type':'codex','model':'gpt-6-luna'},
 'openai-api-terra':{'type':'responses','model':'gpt-6.1-terra','base_url':'https://api.openai.com/v1','key_env':'OPENAI_API_KEY'},
 'openai-api-luna':{'type':'responses','model':'gpt-6-luna','base_url':'https://api.openai.com/v1','key_env':'OPENAI_API_KEY'},
 'opencode-deepseek-v4.1-flash':{'type':'opencode','agent':'plan','model':'opencode-go/deepseek-v4.1-flash'},
 # Same OpenCode Go model through its OpenAI-compatible endpoint: one HTTP request per call,
 # no agent loop, no step limit, no CLI process. Export OPENCODE_API_KEY first.
 'opencode-go-api-deepseek-v4.1-flash':{'type':'openai','base_url':'https://opencode.ai/inference/go/openai/v1','model':'deepseek-v4.1-flash','key_env':'OPENCODE_API_KEY','timeout_seconds':600},
 'claude-sonnet':{'type':'claude','model':'sonnet'},
 'claude-haiku':{'type':'claude','model':'haiku'},
}
PROFILES={
 'openai-api-terra-luna':{'coordinator':'openai-api-terra','generation':'openai-api-luna','validation':'openai-api-luna'},
 'openai-terra-codex-luna':{'coordinator':'openai-api-terra','generation':'codex-luna','validation':'codex-luna'},
 'opencode-deepseek-v4.1':{'coordinator':'opencode-deepseek-v4.1-flash','generation':'opencode-deepseek-v4.1-flash','validation':'opencode-deepseek-v4.1-flash'},
 'opencode-go-api-deepseek-v4.1':{'coordinator':'opencode-go-api-deepseek-v4.1-flash','generation':'opencode-go-api-deepseek-v4.1-flash','validation':'opencode-go-api-deepseek-v4.1-flash'},
 'claude-sonnet-haiku':{'coordinator':'claude-sonnet','generation':'claude-haiku','validation':'claude-haiku'},
}

def install(settings):
    providers=settings.setdefault('providers',{}); profiles=settings.setdefault('profiles',{})
    if not isinstance(providers,dict) or not isinstance(profiles,dict): raise ValueError('providers and profiles must be objects')
    for name,value in PROVIDERS.items(): providers.setdefault(name,copy.deepcopy(value))
    for name,value in PROFILES.items(): profiles.setdefault(name,copy.deepcopy(value))
    return settings
