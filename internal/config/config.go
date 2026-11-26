package config

const (
	Version            = "0.1.1"
	RuntimeVersion     = "0.1.0"
	RuntimeImage       = "glm-53-exlr8-k4-tp4:runtime-0.1.0-arm64"
	ModelVariant       = "exlr8-bit387-kv4-tmr-tp4-v1"
	DefaultServiceName = "glm-53-exlr8-k4-tp4-native"
	WorkerServiceName  = "glm-53-exlr8-k4-tp4-native-worker"
	PublicServiceName  = "GLM 5.3 TP4"
	// PublicModelID is the sole externally visible model identifier shared by
	// deployment records, Pi Agent configuration, and the runtime API.
	PublicModelID          = "GLM-5.3-EXLR8-K4-TP4"
	DefaultMaxOutputTokens = 32768
	DefaultAPIKey          = "ollama"
	DefaultModelName       = PublicModelID

	MinConcurrency       = 1
	DefaultConcurrency   = 8
	MaxConcurrency       = 8
	MinContextLength     = 4096
	DefaultContextLength = 442354
	MaxContextLength     = 442354
	RequiredDeviceCount  = 4
)

type DeploymentMode string

const (
	ModeFixed  DeploymentMode = "quad-tmr-throughput"
	ModeCustom DeploymentMode = "custom"
)

func (m DeploymentMode) Valid() bool {
	return m == "" || m == ModeFixed || m == ModeCustom
}
