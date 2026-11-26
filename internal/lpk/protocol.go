package lpk

const (
	ProtocolVersion     = "1.1"
	MinHostProtocol     = "1.0"
	ArtifactNamespace   = "cloud.lazycat.aipod.glm-53-exlr8-k4-tp4/models"
	NetworkDriveDisplay = "/AI 模型/GLM 5.3 TP4/"
)

type Descriptor struct {
	ProtocolVersion        string                   `json:"protocolVersion"`
	MinHostProtocolVersion string                   `json:"minHostProtocolVersion"`
	Package                string                   `json:"package"`
	Name                   string                   `json:"name"`
	Model                  ModelDescriptor          `json:"model"`
	SupportedDevices       []string                 `json:"supportedDevices"`
	Capabilities           map[string]bool          `json:"capabilities"`
	Artifacts              map[string]ArtifactGroup `json:"artifacts"`
	RuntimeImage           RuntimeImageDescriptor   `json:"runtimeImage"`
	ModelSources           ModelSourcesDescriptor   `json:"modelSources"`
	Modes                  []ModeDescriptor         `json:"modes"`
	Parameters             []ParameterDescriptor    `json:"parameters,omitempty"`
	Highlights             []HighlightDescriptor    `json:"highlights,omitempty"`
}

type ModelSourcesDescriptor struct {
	Policy          string                         `json:"policy"`
	Detection       string                         `json:"detection"`
	RegionProviders map[string]string              `json:"regionProviders,omitempty"`
	Integrity       string                         `json:"integrity"`
	Cache           string                         `json:"cache"`
	TotalSize       int64                          `json:"totalSize"`
	Models          []RuntimeModelSourceDescriptor `json:"models"`
}

type RuntimeModelSourceDescriptor struct {
	Role        string                                    `json:"role"`
	Name        string                                    `json:"name"`
	Destination string                                    `json:"destination"`
	FileCount   int                                       `json:"fileCount"`
	Size        int64                                     `json:"size"`
	Providers   map[string]RuntimeModelProviderDescriptor `json:"providers"`
}

type RuntimeModelProviderDescriptor struct {
	Repository string `json:"repository"`
	Revision   string `json:"revision"`
	Path       string `json:"path,omitempty"`
}

type RuntimeImageDescriptor struct {
	Name               string                                    `json:"name"`
	Source             string                                    `json:"source,omitempty"`
	Image              string                                    `json:"image,omitempty"`
	ImageID            string                                    `json:"imageId,omitempty"`
	RuntimeImageSHA256 string                                    `json:"runtimeImageSha256,omitempty"`
	URL                string                                    `json:"url"`
	Size               int64                                     `json:"size"`
	UnpackedSize       int64                                     `json:"unpackedSize,omitempty"`
	SHA256             string                                    `json:"sha256"`
	Sources            map[string]RuntimeModelProviderDescriptor `json:"sources,omitempty"`
	CDNURL             string                                    `json:"cdnUrl,omitempty"`
}

type ModelDescriptor struct {
	Name               string `json:"name"`
	ContextLength      int    `json:"contextLength"`
	MinContextLength   int    `json:"minContextLength,omitempty"`
	MaxContextLength   int    `json:"maxContextLength,omitempty"`
	SafeReserveBytes   int64  `json:"safeReserveBytes,omitempty"`
	MaxConcurrency     int    `json:"maxConcurrency,omitempty"`
	NetworkDrivePath   string `json:"networkDrivePath"`
	ReuseAcrossDevices bool   `json:"reuseAcrossDevices"`
	RequiredDevices    int    `json:"requiredDevices,omitempty"`
}

type ParameterDescriptor struct {
	ID          string                      `json:"id"`
	Label       string                      `json:"label"`
	Type        string                      `json:"type"`
	Unit        string                      `json:"unit,omitempty"`
	Default     any                         `json:"default"`
	Min         any                         `json:"min,omitempty"`
	Max         any                         `json:"max,omitempty"`
	Step        any                         `json:"step,omitempty"`
	Fixed       bool                        `json:"fixed"`
	Description string                      `json:"description,omitempty"`
	Options     []ParameterOptionDescriptor `json:"options,omitempty"`
}

type ParameterOptionDescriptor struct {
	Value string `json:"value"`
	Label string `json:"label"`
}

type HighlightDescriptor struct {
	Label       string `json:"label"`
	Value       string `json:"value"`
	Description string `json:"description,omitempty"`
}

type ArtifactGroup struct {
	Name       string         `json:"name"`
	Repository string         `json:"repository"`
	Files      []ArtifactFile `json:"files"`
}

type ArtifactFile struct {
	Recipe     string         `json:"-"`
	SourceRole string         `json:"-"`
	Parts      []ArtifactFile `json:"-"`
	Name       string         `json:"name"`
	Size       int64          `json:"size"`
	SHA256     string         `json:"sha256"`
	URLs       []string       `json:"urls,omitempty"`
	URL        string         `json:"url,omitempty"`
}

type ModeDescriptor struct {
	ID          string   `json:"id"`
	Title       string   `json:"title"`
	MaxNumSeqs  int      `json:"maxNumSeqs"`
	Description string   `json:"description"`
	Pros        []string `json:"pros"`
	Cons        []string `json:"cons"`
	Image       string   `json:"image"`
}

type HostDevice struct {
	SerialNumber string `json:"serialNumber"`
	Name         string `json:"name"`
	Model        string `json:"model"`
	TwModel      string `json:"twModel,omitempty"`
	IP           string `json:"ip"`
	AgentPort    int    `json:"agentPort"`
	Online       bool   `json:"online"`
	LastError    string `json:"lastError,omitempty"`
}

type HostDeviceResources struct {
	DiskAvailableBytes   int64 `json:"diskAvailableBytes,omitempty"`
	DiskAvailableKnown   bool  `json:"diskAvailableKnown,omitempty"`
	MemoryTotalBytes     int64 `json:"memoryTotalBytes"`
	MemoryUsedBytes      int64 `json:"memoryUsedBytes"`
	MemoryAvailableBytes int64 `json:"memoryAvailableBytes"`
	VRAMTotalBytes       int64 `json:"vramTotalBytes"`
	VRAMUsedBytes        int64 `json:"vramUsedBytes"`
	VRAMAvailableBytes   int64 `json:"vramAvailableBytes"`
	CapturedAt           int64 `json:"capturedAt"`
}

type ArtifactStatusRequest struct {
	Namespace    string                    `json:"namespace"`
	Artifacts    map[string][]ArtifactFile `json:"artifacts"`
	VerifySHA256 bool                      `json:"verifySha256"`
	MaxModelLen  int                       `json:"maxModelLen,omitempty"`
}

type ArtifactPrepareRequest struct {
	Namespace    string                    `json:"namespace"`
	StoragePath  string                    `json:"storagePath"`
	Artifacts    map[string][]ArtifactFile `json:"artifacts"`
	VerifySHA256 bool                      `json:"verifySha256"`
}

type ArtifactPrepareResponse struct {
	Aria2Log            string                 `json:"aria2Log,omitempty"`
	JobID               string                 `json:"jobId"`
	Status              string                 `json:"status"`
	Phase               string                 `json:"phase,omitempty"`
	Root                string                 `json:"root"`
	Progress            int                    `json:"progress"`
	CurrentBytes        int64                  `json:"currentBytes,omitempty"`
	TotalBytes          int64                  `json:"totalBytes,omitempty"`
	SpeedBytesPerSecond int64                  `json:"speedBytesPerSecond,omitempty"`
	ETASeconds          int64                  `json:"etaSeconds,omitempty"`
	Estimated           bool                   `json:"estimated,omitempty"`
	TotalFiles          int                    `json:"totalFiles,omitempty"`
	CompletedFiles      int                    `json:"completedFiles,omitempty"`
	CurrentFile         string                 `json:"currentFile,omitempty"`
	CurrentFileIndex    int                    `json:"currentFileIndex,omitempty"`
	Files               []ArtifactFileProgress `json:"files,omitempty"`
	Message             string                 `json:"message,omitempty"`
	Error               string                 `json:"error,omitempty"`
}

type ImageLoadRequest struct {
	ImageID     string `json:"imageId,omitempty"`
	StoragePath string `json:"storagePath"`
	Image       string `json:"image,omitempty"`
	Name        string `json:"name"`
	Size        int64  `json:"size"`
	SHA256      string `json:"sha256"`
	Async       bool   `json:"async,omitempty"`
}

type ImageLoadResponse struct {
	JobID               string `json:"jobId,omitempty"`
	Status              string `json:"status,omitempty"`
	Phase               string `json:"phase,omitempty"`
	Message             string `json:"message,omitempty"`
	Name                string `json:"name"`
	Size                int64  `json:"size,omitempty"`
	Loaded              bool   `json:"loaded,omitempty"`
	Reused              bool   `json:"reused,omitempty"`
	Progress            int    `json:"progress"`
	CurrentBytes        int64  `json:"currentBytes,omitempty"`
	TotalBytes          int64  `json:"totalBytes,omitempty"`
	SpeedBytesPerSecond int64  `json:"speedBytesPerSecond,omitempty"`
	ETASeconds          int64  `json:"etaSeconds,omitempty"`
	Estimated           bool   `json:"estimated,omitempty"`
	Error               string `json:"error,omitempty"`
}

type ArtifactFileProgress struct {
	Role            string `json:"role"`
	Name            string `json:"name"`
	Status          string `json:"status"`
	DownloadedBytes int64  `json:"downloadedBytes"`
	TotalBytes      int64  `json:"totalBytes"`
	Progress        int    `json:"progress"`
}

type ArtifactProgress struct {
	TotalFiles          int                    `json:"totalFiles,omitempty"`
	CompletedFiles      int                    `json:"completedFiles,omitempty"`
	CurrentFile         string                 `json:"currentFile,omitempty"`
	CurrentFileIndex    int                    `json:"currentFileIndex,omitempty"`
	Progress            int                    `json:"progress"`
	Phase               string                 `json:"phase,omitempty"`
	CurrentBytes        int64                  `json:"currentBytes,omitempty"`
	TotalBytes          int64                  `json:"totalBytes,omitempty"`
	SpeedBytesPerSecond int64                  `json:"speedBytesPerSecond,omitempty"`
	ETASeconds          int64                  `json:"etaSeconds,omitempty"`
	Estimated           bool                   `json:"estimated,omitempty"`
	Message             string                 `json:"message,omitempty"`
	Files               []ArtifactFileProgress `json:"files,omitempty"`
	ImageLoaded         bool                   `json:"-"`
}

type HostCapabilities struct {
	ProtocolVersion    string          `json:"protocolVersion"`
	ArtifactDownloader string          `json:"artifactDownloader,omitempty"`
	Capabilities       map[string]bool `json:"capabilities,omitempty"`
}

type ArtifactStatus struct {
	Root      string          `json:"root"`
	Ready     bool            `json:"ready"`
	Artifacts map[string]bool `json:"artifacts,omitempty"`
	Missing   []string        `json:"missing,omitempty"`
	YarnReady bool            `json:"yarnReady,omitempty"`
}

type HostProcessStatus struct {
	OllamaPs []HostOllamaProcess          `json:"ollamaPs"`
	Services map[string]HostServiceStatus `json:"services"`
}

type ProcessStopRequest struct {
	PackageIDs []string `json:"packageIds"`
}

type HostOllamaProcess struct {
	PackageID   string `json:"pkgId"`
	Name        string `json:"name"`
	Model       string `json:"model"`
	MemoryUsage uint64 `json:"memoryUsage"`
}

type HostServiceStatus struct {
	MemoryUsage uint64 `json:"memoryUsage"`
}

type HostServiceDeployStatus struct {
	ServiceID         string `json:"serviceId"`
	Stage             string `json:"stage"`
	Status            string `json:"status,omitempty"`
	Progress          int    `json:"progress"`
	AggregateProgress bool   `json:"aggregateProgress,omitempty"`
	PhaseProgress     int    `json:"phaseProgress,omitempty"`
	Estimated         bool   `json:"estimated,omitempty"`
	Message           string `json:"message,omitempty"`
	State             string `json:"state,omitempty"`
	Health            string `json:"health,omitempty"`
	CurrentImage      string `json:"currentImage,omitempty"`
	CurrentLayer      string `json:"currentLayer,omitempty"`
	Current           int64  `json:"current,omitempty"`
	Total             int64  `json:"total,omitempty"`
	StartedAt         int64  `json:"startedAt,omitempty"`
	UpdatedAt         int64  `json:"updatedAt,omitempty"`
	FinishedAt        int64  `json:"finishedAt,omitempty"`
	Error             string `json:"error,omitempty"`
}

type DeployServiceRequest struct {
	ServiceID     string            `json:"serviceId"`
	Compose       string            `json:"compose"`
	ForceRecreate bool              `json:"forceRecreate"`
	DirOverWrite  bool              `json:"dirOverWrite"`
	ExtraEnv      map[string]string `json:"extraEnv,omitempty"`
}

type PiAgentConfigResponse struct {
	Path      string         `json:"path"`
	Config    map[string]any `json:"config"`
	Generated bool           `json:"generated"`
}

type HealthRequest struct {
	Port int    `json:"port"`
	Path string `json:"path"`
}

type HealthResponse struct {
	Healthy    bool   `json:"healthy"`
	StatusCode int    `json:"statusCode,omitempty"`
	Body       string `json:"body,omitempty"`
	Error      string `json:"error,omitempty"`
}

type ImageStatusRequest struct {
	Image   string `json:"image"`
	ImageID string `json:"imageId"`
}

type ImageStatusResponse struct {
	Ready   bool   `json:"ready"`
	ImageID string `json:"imageId"`
}

type HostServiceResourceUsage struct {
	DiskUsageBytes   int64 `json:"diskUsageBytes"`
	ReclaimableBytes int64 `json:"reclaimableBytes"`
	Estimated        bool  `json:"estimated"`
}

type ImageCleanupRequest struct {
	Force bool `json:"force"`
}

type ImageCleanupResponse struct {
	TempArchiveRemoved bool  `json:"tempArchiveRemoved"`
	ImagesDeleted      int   `json:"imagesDeleted"`
	SpaceReclaimed     int64 `json:"spaceReclaimed"`
}

type CacheRestoreRequest struct {
	StoragePath        string `json:"storagePath"`
	ServiceID          string `json:"serviceId"`
	Name               string `json:"name"`
	Size               int64  `json:"size"`
	SHA256             string `json:"sha256"`
	Fingerprint        string `json:"fingerprint"`
	RuntimeImageSHA256 string `json:"runtimeImageSha256"`
}

type CacheRestoreResponse struct {
	Name     string `json:"name"`
	Size     int64  `json:"size"`
	Restored bool   `json:"restored"`
	Reused   bool   `json:"reused,omitempty"`
}

type RuntimeCacheArtifact struct {
	Name               string `json:"name"`
	Size               int64  `json:"size"`
	SHA256             string `json:"sha256"`
	Fingerprint        string `json:"fingerprint"`
	RuntimeImageSHA256 string `json:"runtimeImageSha256"`
	LayoutVersion      int    `json:"layoutVersion"`
}

type RuntimeCacheLookupRequest struct {
	StoragePath        string   `json:"storagePath"`
	ServiceID          string   `json:"serviceId"`
	Fingerprint        string   `json:"fingerprint"`
	RuntimeImageSHA256 string   `json:"runtimeImageSha256"`
	Names              []string `json:"names"`
}

type RuntimeCacheLookupResponse struct {
	Caches []RuntimeCacheArtifact `json:"caches"`
}

type CacheExportRequest struct {
	StoragePath        string `json:"storagePath"`
	ServiceID          string `json:"serviceId"`
	Name               string `json:"name"`
	Fingerprint        string `json:"fingerprint"`
	RuntimeImageSHA256 string `json:"runtimeImageSha256"`
}

type CacheExportResponse struct {
	RuntimeCacheArtifact
	Exported bool `json:"exported"`
	Reused   bool `json:"reused,omitempty"`
}
