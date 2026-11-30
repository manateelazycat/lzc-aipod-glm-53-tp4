package lpk

import (
	"bytes"
	"context"
	"crypto/rand"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"glm53-exlr8-k4-tp4-platform/internal/config"
)

//go:embed web/index.html
var indexHTML []byte

//go:embed runtime-image-manifest.json
var runtimeImageManifest []byte

//go:embed model-manifest.json
var modelManifestJSON []byte

const (
	PackageID               = "cloud.lazycat.aipod.glm-53-exlr8-k4-tp4"
	DefaultPort             = 8080
	DefaultBackend          = "http://host.lzcapp:40794"
	defaultDataFile         = "deployments.json"
	glmAPIPort              = 18964
	glmS2Port               = 17341
	glmFabricPort           = 18600
	dsvMinContextLength     = config.MinContextLength
	dsvDefaultContextLength = config.DefaultContextLength
	dsvMaxContextLength     = config.MaxContextLength
	dsvConcurrency          = config.DefaultConcurrency
	dsvRequiredDevices      = config.RequiredDeviceCount
	dsvDefaultModelProvider = "modelscope"
	// Verified TP=4 unified memory budget per 128 GiB Thor node (~72.4 GiB .dsw
	// + 1 GiB Engram cache + ~2 GiB ViT on rank 0 + 20 GiB KV session pool + margin).
	dsvMinimumMemoryBytes  = int64(100 << 30)
	defaultHTTPTimeout     = 20 * time.Second
	processStopTimeout     = 2 * time.Minute
	piAgentConfigTarget    = "~/.pi/agent/models.json"
	piAgentConfigDirectory = "pi-agent"
	deploymentTimeout      = 48 * time.Hour

	progressCheckStart       = 0
	progressCheckSpan        = 5
	progressStopStart        = 5
	progressStopSpan         = 5
	progressDownloadStart    = 10
	progressDownloadSpan     = 25
	progressVerifyStart      = 35
	progressVerifySpan       = 5
	progressTransferStart    = 40
	progressTransferSpan     = 15
	progressImageLoadStart   = 55
	progressImageLoadSpan    = 13
	progressServicePullStart = 68
	progressServicePullSpan  = 4
	progressServiceStart     = 72
	progressServiceStartSpan = 8
	progressModelStart       = 72
	progressModelSpan        = 6
	progressModelVerifyStart = 78
	progressModelVerifySpan  = 2
	progressWeightsStart     = 80
	progressWeightsSpan      = 8
	progressKVStart          = 88
	progressKVSpan           = 6
	progressKernelStart      = 94
	progressKernelSpan       = 3
	progressHealthStart      = 97
	progressHealthSpan       = 2
)

type Device struct {
	SerialNumber string `json:"serialNumber"`
	Name         string `json:"name"`
	Model        string `json:"model"`
	TwModel      string `json:"twModel,omitempty"`
	IP           string `json:"ip"`
	Port         int    `json:"port"`
	AgentPort    int    `json:"agentPort,omitempty"`
	Online       bool   `json:"online"`
	ModelReady   bool   `json:"modelReady"`
	LastError    string `json:"lastError,omitempty"`
}

type DeploymentLog struct {
	Timestamp time.Time `json:"timestamp"`
	Message   string    `json:"message"`
}

func (d Device) NameOrSerial() string {
	if strings.TrimSpace(d.Name) != "" {
		return d.Name
	}
	return d.SerialNumber
}

type DeploymentRecord struct {
	Benchmark            bool                   `json:"benchmark,omitempty"`
	OpticalNetwork       *opticalNetwork        `json:"opticalNetwork,omitempty"`
	PreparedCacheKeys    map[string]string      `json:"preparedCacheKeys,omitempty"`
	DiskSpaceFailure     bool                   `json:"diskSpaceFailure,omitempty"`
	Phase                string                 `json:"phase"`
	MemoryUsageBytes     int64                  `json:"memoryUsageBytes"`
	DiskUsageBytes       int64                  `json:"diskUsageBytes"`
	ReclaimableBytes     int64                  `json:"reclaimableBytes"`
	DiskUsageEstimated   bool                   `json:"diskUsageEstimated"`
	StopProtected        bool                   `json:"-"`
	ProtectedProcessIDs  []string               `json:"-"`
	RestartOnly          bool                   `json:"-"`
	ID                   string                 `json:"id"`
	ModelName            string                 `json:"modelName"`
	ModelVersion         string                 `json:"modelVersion"`
	ModelVariant         string                 `json:"modelVariant,omitempty"`
	ModelID              string                 `json:"modelId"`
	APIKey               string                 `json:"apiKey"`
	SerialNumber         string                 `json:"serialNumber"`
	SerialNumbers        []string               `json:"serialNumbers,omitempty"`
	DeviceName           string                 `json:"deviceName"`
	DeviceModel          string                 `json:"deviceModel"`
	Mode                 string                 `json:"mode"`
	MaxNumSeqs           int                    `json:"maxNumSeqs"`
	Concurrency          int                    `json:"concurrency"`
	ContextLength        int                    `json:"contextLength"`
	ModelProvider        string                 `json:"modelProvider"`
	EstimatedMemoryBytes int64                  `json:"estimatedMemoryBytes,omitempty"`
	RemainingMemoryBytes int64                  `json:"remainingMemoryBytes,omitempty"`
	MaxConcurrency       int                    `json:"maxConcurrency,omitempty"`
	Image                string                 `json:"image"`
	Status               string                 `json:"status"`
	Stage                string                 `json:"stage"`
	Message              string                 `json:"message"`
	StartedAt            time.Time              `json:"startedAt"`
	FinishedAt           time.Time              `json:"finishedAt,omitempty"`
	ElapsedSeconds       float64                `json:"elapsedSeconds"`
	Progress             int                    `json:"progress"`
	PhaseProgress        int                    `json:"phaseProgress"`
	CurrentBytes         int64                  `json:"currentBytes,omitempty"`
	TotalBytes           int64                  `json:"totalBytes,omitempty"`
	SpeedBytesPerSecond  int64                  `json:"speedBytesPerSecond,omitempty"`
	ETASeconds           int64                  `json:"etaSeconds,omitempty"`
	Estimated            bool                   `json:"estimated,omitempty"`
	TotalFiles           int                    `json:"totalFiles,omitempty"`
	CompletedFiles       int                    `json:"completedFiles,omitempty"`
	CurrentFile          string                 `json:"currentFile,omitempty"`
	CurrentFileIndex     int                    `json:"currentFileIndex,omitempty"`
	Files                []ArtifactFileProgress `json:"files,omitempty"`
	APIURL               string                 `json:"apiUrl,omitempty"`
	Accessible           bool                   `json:"accessible"`
	AutoStart           *bool                  `json:"autoStart,omitempty"`
	Error                string                 `json:"error,omitempty"`
	PiAgentConfigPath    string                 `json:"piAgentConfigPath,omitempty"`
	PiAgentConfigReady   bool                   `json:"piAgentConfigReady,omitempty"`
	Logs                 []DeploymentLog        `json:"logs,omitempty"`
	StopExisting         bool                   `json:"-"`
	UserID               string                 `json:"-"`
}

type persistedDeploymentRecord struct {
	DeploymentRecord
	UserID string `json:"userId,omitempty"`
}

type deployRequest struct {
	Benchmark           bool `json:"benchmark,omitempty"`
	CleanupDisk         bool `json:"cleanupDisk"`
	ForceCleanupDisk    bool `json:"forceCleanupDisk"`
	previousDiskFailure bool
	localRestart        bool
	SerialNumber        string         `json:"serialNumber"`
	SerialNumbers       []string       `json:"serialNumbers"`
	Mode                string         `json:"mode"`
	Concurrency         int            `json:"concurrency"`
	ContextLength       int            `json:"contextLength"`
	MaxNumSeqs          int            `json:"maxNumSeqs"`
	MaxModelLen         int            `json:"maxModelLen"`
	StopExisting        bool           `json:"stopExisting"`
	AutoStart           *bool    `json:"autoStart,omitempty"`
	StopProtected       bool           `json:"stopProtected"`
	ProtectedProcessIDs []string       `json:"protectedProcessIds"`
	Parameters          map[string]any `json:"parameters"`
}

type deploymentSettings struct {
	Concurrency   int
	ContextLength int
	ModelProvider string
}

type Server struct {
	backendURL       string
	dataPath         string
	client           *http.Client
	stopClient       *http.Client
	deploymentClient *http.Client

	mu                sync.RWMutex
	deploymentStartMu sync.Mutex
	records           map[string]*DeploymentRecord
	devices           map[string][]Device
	cancelFuncs       map[string]context.CancelFunc
	artifactMu        chan struct{}
	stop              chan struct{}
	closeOnce         sync.Once
	deploymentWG      sync.WaitGroup
	deviceSwitchLocks map[string]chan struct{}
}

func NewServer(backendURL, dataDir string) (*Server, error) {
	if strings.TrimSpace(backendURL) == "" {
		backendURL = DefaultBackend
	}
	if strings.TrimSpace(dataDir) == "" {
		dataDir = os.Getenv("LZC_AGENT_DATA_DIR")
	}
	if strings.TrimSpace(dataDir) == "" {
		dataDir = "/lzcapp/var/glm-53-exlr8-k4-tp4"
	}
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return nil, fmt.Errorf("create LPK data directory: %w", err)
	}
	s := &Server{
		backendURL:       strings.TrimRight(backendURL, "/"),
		dataPath:         filepath.Join(dataDir, defaultDataFile),
		client:           &http.Client{Timeout: defaultHTTPTimeout},
		stopClient:       &http.Client{Timeout: processStopTimeout},
		deploymentClient: &http.Client{Timeout: deploymentTimeout},
		records:          make(map[string]*DeploymentRecord),
		devices:          make(map[string][]Device),
		cancelFuncs:      make(map[string]context.CancelFunc),
		artifactMu:       make(chan struct{} , 1),
		stop:             make(chan struct{}),
	}
	s.artifactMu <- struct{}{}
	if err := s.load(); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *Server) Close() {
	s.closeOnce.Do(func() { close(s.stop) })
	s.mu.Lock()
	for _, cancel := range s.cancelFuncs {
		cancel()
	}
	s.mu.Unlock()
	s.deploymentWG.Wait()
	s.mu.Lock()
	_ = s.flushLocked()
	s.mu.Unlock()
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/v1/health", s.health)
	mux.HandleFunc("/api/v1/descriptor", s.descriptor)
	mux.HandleFunc("/api/v1/devices", s.listDevices)
	mux.HandleFunc("/api/v1/deployments/requirements", s.requirements)
	mux.HandleFunc("/api/v1/deployments", s.deployments)
	mux.HandleFunc("/api/v1/deployments/", s.deployment)
	mux.HandleFunc("/api/health", s.health)
	mux.HandleFunc("/api/catalog", s.descriptor)
	mux.HandleFunc("/api/devices", s.listDevices)
	mux.HandleFunc("/api/deployments/requirements", s.requirements)
	mux.HandleFunc("/api/deployments", s.deployments)
	mux.HandleFunc("/api/deployments/", s.deployment)
	mux.HandleFunc("/", s.static)
	return withJSONHeaders(mux)
}

func withJSONHeaders(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		if origin := strings.TrimSpace(r.Header.Get("Origin")); origin != "" {
			w.Header().Set("Access-Control-Allow-Origin", origin)
			w.Header().Set("Access-Control-Allow-Credentials", "true")
			w.Header().Set("Vary", "Origin")
		} else {
			w.Header().Set("Access-Control-Allow-Origin", "*")
		}
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, X-HC-User-ID")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (s *Server) health(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "package": PackageID, "protocolVersion": ProtocolVersion})
}

func (s *Server) descriptor(w http.ResponseWriter, _ *http.Request) {
	image := runtimeImageDescriptor()
	if err := validateRuntimeImageDescriptor(image); err != nil {
		writeError(w, http.StatusInternalServerError, fmt.Errorf("runtime image metadata is invalid: %w", err))
		return
	}
	runtimeArtifact := ArtifactFile{Name: image.Name, Size: image.Size, SHA256: image.SHA256, URL: image.URL}
	modelSources, err := modelSourcesDescriptor()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	writeJSON(w, http.StatusOK, Descriptor{
		ProtocolVersion:        ProtocolVersion,
		MinHostProtocolVersion: MinHostProtocol,
		Package:                PackageID,
		Name:                   config.PublicServiceName,
		Model: ModelDescriptor{
			Name:               config.PublicServiceName,
			ContextLength:      dsvDefaultContextLength,
			MinContextLength:   dsvMinContextLength,
			MaxContextLength:   dsvMaxContextLength,
			MaxConcurrency:     config.MaxConcurrency,
			RequiredDevices:    dsvRequiredDevices,
			NetworkDrivePath:   NetworkDriveDisplay,
			ReuseAcrossDevices: true,
		},
		SupportedDevices: []string{"T5000"},
		Capabilities: map[string]bool{
			"imageInput":               false,
			"videoInput":               false,
			"multiMachine":             true,
			"networkDriveReuse":        true,
			"prebuiltImages":           true,
			"stopExistingConfirmation": true,
			"cancelDeployment":         true,
			"unifiedProgress":          true,
			"diskSpaceCleanup":         true,
			"runtimeCache":             true,
			"dynamicRuntimeCache":      true,
			"imagePreflight":           true,
			"restartStopped":           true, "deployWithoutStart": true,
			"retryDeployment":          true,
			"deleteArtifacts":          true,
			"modelResources":           true,
			"customConcurrency":        true,
			"customContextLength":      true,
			"descriptorParameters":     true,
			"hideFixedSettings":        true,
			"selectiveProcessStop":     true,
			"piAgentConfig":            true,
			"runtimeModelDownload":     true,
			"modelSourceSelection":     true,
			"ociRuntimePull":           false,
		},
		Artifacts: map[string]ArtifactGroup{
			"runtime-image": {
				Name:       "GLM 5.3 TP4 预构建运行环境（不含模型权重）",
				Repository: runtimeArchiveRepository(image),
				Files:      []ArtifactFile{runtimeArtifact},
			},
		},
		RuntimeImage: runtimeImageDescriptor(),
		ModelSources: modelSources,
		Modes: []ModeDescriptor{{
			ID:          string(config.ModeFixed),
			Title:       "四机光交换 TMR 零拷贝 TP=4 模式",
			MaxNumSeqs:  config.MaxConcurrency,
			Description: "四台 T5000 通过光交换机与 TMR 零拷贝驱动组成 TP=4 环网，GLM-5.3 744B MoE EXLR8 bit387 (K4/K3) 纯净路由精度，INT4 KV 与 DFlash2+MTP 投机解码，最高支持 442K 上下文。",
		}},
		Parameters: []ParameterDescriptor{
			{ID: "concurrency", Label: "并发数", Type: "integer", Unit: "路", Default: dsvConcurrency, Min: config.MinConcurrency, Max: config.MaxConcurrency, Step: 1, Fixed: false},
			{ID: "contextLength", Label: "上下文长度", Type: "integer", Unit: "tokens", Default: dsvDefaultContextLength, Min: dsvMinContextLength, Max: dsvMaxContextLength, Step: 1, Fixed: false},
			{ID: "modelProvider", Label: "下载源", Type: "select", Default: dsvDefaultModelProvider, Fixed: false, Description: "模型与运行环境从所选平台下载并校验到懒猫网盘，再分发到四台算力舱。", Options: []ParameterOptionDescriptor{
				{Value: "modelscope", Label: "ModelScope"},
				{Value: "huggingface", Label: "Hugging Face"},
			}},
		},
	})
}

func runtimeImageSize() int64 {
	v, _ := strconv.ParseInt(strings.TrimSpace(os.Getenv("GLM53_K4_TP4_RUNTIME_IMAGE_SIZE")), 10, 64)
	return v
}

func runtimeImageDescriptor() RuntimeImageDescriptor {
	var embedded RuntimeImageDescriptor
	_ = json.Unmarshal(runtimeImageManifest, &embedded)
	if value := strings.TrimSpace(os.Getenv("GLM53_K4_TP4_RUNTIME_IMAGE_NAME")); value != "" {
		embedded.Name = value
	}
	if value := strings.TrimSpace(os.Getenv("GLM53_K4_TP4_RUNTIME_IMAGE_SOURCE")); value != "" {
		embedded.Source = value
	}
	if value := strings.TrimSpace(os.Getenv("GLM53_K4_TP4_RUNTIME_IMAGE_REFERENCE")); value != "" {
		embedded.Image = value
	}
	if value := strings.TrimSpace(os.Getenv("GLM53_K4_TP4_RUNTIME_IMAGE_URL")); value != "" {
		embedded.URL = value
		embedded.CDNURL = ""
	}
	if value := runtimeImageSize(); value > 0 {
		embedded.Size = value
	}
	if value := strings.TrimSpace(os.Getenv("GLM53_K4_TP4_RUNTIME_IMAGE_SHA256")); value != "" {
		embedded.SHA256 = value
	}
	if value := strings.TrimSpace(os.Getenv("GLM53_K4_TP4_RUNTIME_IMAGE_ID")); value != "" {
		embedded.ImageID = value
	}
	if value := strings.TrimSpace(os.Getenv("GLM53_K4_TP4_RUNTIME_IMAGE_IDENTITY_SHA256")); value != "" {
		embedded.RuntimeImageSHA256 = value
	}
	return embedded
}

func validateRuntimeImageDescriptor(image RuntimeImageDescriptor) error {
	if image.Name == "" || filepath.Base(image.Name) != image.Name || strings.ContainsAny(image.Name, "\\/\r\n\x00") {
		return errors.New("runtime image archive name is invalid")
	}
	if image.Size <= 0 || image.UnpackedSize < 0 || len(image.SHA256) != 64 {
		return errors.New("runtime image metadata is incomplete")
	}
	if _, err := hex.DecodeString(image.SHA256); err != nil {
		return errors.New("runtime image SHA256 is invalid")
	}
	if image.Source != "" && !strings.EqualFold(image.Source, "archive") {
		return errors.New("runtime image source is unsupported")
	}
	if image.Image != "" && image.Image != config.RuntimeImage {
		return errors.New("runtime archive image reference does not match the release image")
	}
	if image.ImageID != "" && !validRuntimeImageID(image.ImageID) {
		return errors.New("runtime image ID is invalid")
	}
	if image.RuntimeImageSHA256 != "" {
		if !validSHA256(image.RuntimeImageSHA256) || image.Image == "" || !strings.EqualFold(image.RuntimeImageSHA256, strings.TrimPrefix(image.ImageID, "sha256:")) {
			return errors.New("runtime archive immutable image identity is invalid")
		}
	}
	return validateRuntimeArchiveURL(image)
}

func validRuntimeImageID(value string) bool {
	value = strings.TrimSpace(value)
	if len(value) != len("sha256:")+64 || !strings.HasPrefix(strings.ToLower(value), "sha256:") {
		return false
	}
	_, err := hex.DecodeString(value[len("sha256:"):])
	return err == nil
}

func runtimeImageIdentitySHA256(image RuntimeImageDescriptor) string {
	if value := strings.TrimSpace(image.RuntimeImageSHA256); value != "" {
		return strings.ToLower(strings.TrimPrefix(value, "sha256:"))
	}
	return strings.ToLower(strings.TrimPrefix(image.SHA256, "sha256:"))
}

func (s *Server) requireAria2Downloader(ctx context.Context, userID string) error {
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/capabilities"), nil, userID)
	if err != nil {
		return fmt.Errorf("host capabilities request failed: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return fmt.Errorf("host capabilities returned %s: %s", resp.Status, strings.TrimSpace(string(body)))
	}
	var capabilities HostCapabilities
	if err := json.NewDecoder(resp.Body).Decode(&capabilities); err != nil {
		return fmt.Errorf("decode host capabilities: %w", err)
	}
	if capabilities.ArtifactDownloader != "aria2" || !capabilities.Capabilities["artifactDownload"] {
		return errors.New("host does not provide the required Aria2 artifact downloader")
	}
	return nil
}

func (s *Server) prepareNetworkArtifacts(ctx context.Context, userID, provider string, includeModels, includeImage bool, onProgress func(ArtifactProgress), modelStatuses ...ArtifactStatus) (ArtifactStatus, error) {
	if !includeModels && !includeImage {
		root, err := networkDriveRoot(userID)
		return ArtifactStatus{Ready: true, Root: root}, err
	}
	select {
	case <-ctx.Done():
		return ArtifactStatus{}, ctx.Err()
	case <-s.artifactMu:
	}
	defer func() { s.artifactMu <- struct{}{} }()

	image, err := runtimeImageForProvider(provider)
	if err != nil {
		return ArtifactStatus{}, err
	}
	if err := s.requireAria2Downloader(ctx, userID); err != nil {
		return ArtifactStatus{}, err
	}
	artifacts := make(map[string][]ArtifactFile)
	if includeModels {
		artifacts, _, err = missingModelArtifacts(provider, modelStatuses...)
		if err != nil {
			return ArtifactStatus{}, err
		}
	}
	if includeImage {
		artifacts["runtime-image"] = []ArtifactFile{{Name: image.Name, Size: image.Size, SHA256: image.SHA256, URL: image.URL}}
	}
	artifacts = downloadArtifacts(artifacts)
	request := ArtifactPrepareRequest{
		Namespace:    ArtifactNamespace,
		StoragePath:  strings.Trim(NetworkDriveDisplay, "/"),
		VerifySHA256: true,
		Artifacts:    artifacts,
	}
	response, err := s.requestArtifactPreparation(ctx, userID, request)
	if err != nil {
		return ArtifactStatus{}, err
	}
	for {
		if onProgress != nil {
			onProgress(artifactProgressFromResponse(response))
		}
		if response.Status == "succeeded" {
			break
		}
		if response.Status == "failed" || response.Status == "canceled" {
			message := strings.TrimSpace(response.Error)
			if response.Aria2Log != "" {
				message += "\n" + response.Aria2Log
			}
			if message == "" {
				message = strings.TrimSpace(response.Message)
			}
			if message == "" {
				message = "主项目 Aria2 模型制品下载失败"
			}
			return ArtifactStatus{}, errors.New(message)
		}
		if strings.TrimSpace(response.JobID) == "" {
			return ArtifactStatus{}, errors.New("主项目未返回模型制品下载任务 ID")
		}
		select {
		case <-ctx.Done():
			cancelCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			_, _ = s.postArtifactPreparationCancel(cancelCtx, userID, response.JobID)
			cancel()
			return ArtifactStatus{}, ctx.Err()
		case <-time.After(time.Second):
		}
		response, err = s.fetchArtifactPreparationResuming(ctx, userID, response.JobID, request)
		if err != nil {
			return ArtifactStatus{}, err
		}
	}
	root, err := networkDriveRoot(userID)
	if err != nil {
		return ArtifactStatus{}, err
	}
	return ArtifactStatus{Ready: true, Root: root}, nil
}

func (s *Server) fetchDeviceModelStatus(ctx context.Context, serialNumber, userID, provider string, verifySHA256 bool, ranks ...int) (ArtifactStatus, error) {
	artifacts, _, err := modelArtifacts(provider, ranks...)
	if err != nil {
		return ArtifactStatus{}, err
	}
	request := ArtifactStatusRequest{Namespace: ArtifactNamespace, Artifacts: artifacts, VerifySHA256: verifySHA256}
	var status ArtifactStatus
	client := s.client
	if verifySHA256 {
		client = s.deploymentClient
	}
	err = s.postHostJSONWithClient(ctx, client, "/devices/"+url.PathEscape(serialNumber)+"/artifacts/status", request, userID, &status)
	return status, err
}

func (s *Server) loadPreparedRuntimeImage(ctx context.Context, serialNumber, userID string, image RuntimeImageDescriptor, onProgress func(ArtifactProgress)) error {
	storagePath := strings.Trim(NetworkDriveDisplay, "/")
	var response ImageLoadResponse
	if err := s.postHostJSONWithClient(ctx, s.deploymentClient, "/devices/"+url.PathEscape(serialNumber)+"/images/load", ImageLoadRequest{
		StoragePath: storagePath,
		Image:       config.RuntimeImage,
		ImageID:     image.ImageID,
		Name:        image.Name,
		Size:        image.Size,
		SHA256:      image.SHA256,
		Async:       true,
	}, userID, &response); err != nil {
		return err
	}
	for {
		if onProgress != nil {
			onProgress(imageLoadProgress(image, response))
		}
		if response.Loaded || response.Status == "succeeded" {
			return nil
		}
		if response.Status == "failed" || response.Status == "canceled" {
			message := strings.TrimSpace(response.Error)
			if message == "" {
				message = strings.TrimSpace(response.Message)
			}
			if message == "" {
				message = "算力舱镜像导入失败"
			}
			return errors.New(message)
		}
		if response.JobID == "" {
			return errors.New("主项目未确认运行镜像已导入算力舱")
		}
		select {
		case <-ctx.Done():
			cancelCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			_, _ = s.postImageLoadCancel(cancelCtx, serialNumber, userID, response.JobID)
			cancel()
			return ctx.Err()
		case <-time.After(time.Second):
		}
		var err error
		response, err = s.fetchImageLoad(ctx, serialNumber, userID, response.JobID)
		if err != nil {
			return err
		}
	}
}

type uploadProgressReader struct {
	reader     io.Reader
	read       int64
	total      int64
	lastEmit   time.Time
	onProgress func(int64, int64)
}

func (reader *uploadProgressReader) Read(buffer []byte) (int, error) {
	count, err := reader.reader.Read(buffer)
	reader.read += int64(count)
	if reader.onProgress != nil && (err != nil || reader.read == reader.total || time.Since(reader.lastEmit) >= time.Second) {
		reader.onProgress(reader.read, reader.total)
		reader.lastEmit = time.Now()
	}
	return count, err
}

func (s *Server) uploadModelArtifact(ctx context.Context, serialNumber, userID, root, role string, file ArtifactFile, onProgress func(int64, int64)) (bool, error) {
	root = filepath.Clean(root)
	wantRoot, err := networkDriveRoot(userID)
	if err != nil {
		return false, err
	}
	if root != filepath.Clean(wantRoot) || filepath.Base(role) != role || filepath.Base(file.Name) != file.Name {
		return false, errors.New("模型制品路径无效")
	}
	input, err := openArtifactInput(filepath.Join(root, role), file)
	if err != nil {
		return false, err
	}
	defer input.Close()

	pipeReader, pipeWriter := io.Pipe()
	writer := multipart.NewWriter(pipeWriter)
	contentType := writer.FormDataContentType()
	producerDone := make(chan error, 1)
	go func() {
		fail := func(producerErr error) {
			_ = pipeWriter.CloseWithError(producerErr)
			producerDone <- producerErr
		}
		for _, field := range []struct{ name, value string }{
			{name: "namespace", value: ArtifactNamespace},
			{name: "role", value: role},
			{name: "name", value: file.Name},
			{name: "size", value: strconv.FormatInt(file.Size, 10)},
			{name: "sha256", value: file.SHA256},
		} {
			if err := writer.WriteField(field.name, field.value); err != nil {
				fail(err)
				return
			}
		}
		part, err := writer.CreateFormFile("file", file.Name)
		if err != nil {
			fail(err)
			return
		}
		tracked := &uploadProgressReader{reader: io.LimitReader(input, file.Size+1), total: file.Size, onProgress: onProgress}
		if _, err := io.Copy(part, tracked); err != nil {
			fail(err)
			return
		}
		if err := writer.Close(); err != nil {
			fail(err)
			return
		}
		if err := pipeWriter.Close(); err != nil {
			producerDone <- err
			return
		}
		producerDone <- nil
	}()

	response, err := s.newRequestWithClient(ctx, s.deploymentClient, http.MethodPost,
		s.hostPath("/devices/"+url.PathEscape(serialNumber)+"/artifacts/upload"), pipeReader, contentType, userID)
	if err != nil {
		_ = pipeReader.CloseWithError(err)
		<-producerDone
		return false, err
	}
	defer response.Body.Close()
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(response.Body, 1<<20))
		_ = pipeReader.Close()
		<-producerDone
		return false, hostResponseError(response.Status, body)
	}
	var result struct {
		Reused bool `json:"reused"`
	}
	decodeErr := json.NewDecoder(response.Body).Decode(&result)
	producerErr := <-producerDone
	if decodeErr != nil {
		return false, decodeErr
	}
	if producerErr != nil {
		return false, producerErr
	}
	return result.Reused, nil
}

func (s *Server) prepareDeviceModels(ctx context.Context, serialNumber, userID, provider, root string, onProgress func(int64, int64, int, int, ArtifactFile), ranks ...int) (ArtifactStatus, error) {
	_, _, err := modelArtifacts(provider)
	if err != nil {
		return ArtifactStatus{}, err
	}
	status, err := s.fetchDeviceModelStatus(ctx, serialNumber, userID, provider, true, ranks...)
	if err != nil {
		return ArtifactStatus{}, err
	}
	if status.Ready {
		return status, nil
	}
	artifacts, total, err := missingModelArtifactsForRanks(provider, ranks, status)
	if err != nil {
		return ArtifactStatus{}, err
	}
	completedBytes := int64(0)
	fileIndex := 0
	fileTotal := 0
	for _, files := range artifacts {
		fileTotal += len(files)
	}
	for role, files := range artifacts {
		for _, file := range files {
			fileIndex++
			base := completedBytes
			_, err := s.uploadModelArtifact(ctx, serialNumber, userID, root, role, file, func(current, _ int64) {
				if onProgress != nil {
					onProgress(base+current, total, fileIndex, fileTotal, file)
				}
			})
			if err != nil {
				return ArtifactStatus{}, fmt.Errorf("传输模型文件 %s 失败: %w", file.Name, err)
			}
			completedBytes += file.Size
		}
	}
	status, err = s.fetchDeviceModelStatus(ctx, serialNumber, userID, provider, false, ranks...)
	if err != nil {
		return ArtifactStatus{}, err
	}
	if !status.Ready {
		return status, fmt.Errorf("算力舱模型缓存不完整: %s", strings.Join(status.Missing, ", "))
	}
	return status, nil
}

func imageLoadProgress(image RuntimeImageDescriptor, response ImageLoadResponse) ArtifactProgress {
	phase := strings.TrimSpace(response.Phase)
	if phase == "" {
		phase = strings.TrimSpace(response.Status)
	}
	if phase == "completed" || response.Loaded || response.Reused {
		phase = "completed"
	}
	if phase == "queued" {
		phase = "transferring"
	}
	current := response.CurrentBytes
	total := response.TotalBytes
	if total <= 0 {
		total = image.Size
	}
	if current <= 0 && response.Progress > 0 && total > 0 {
		current = total * int64(response.Progress) / 100
	}
	if response.Loaded || response.Reused || response.Status == "succeeded" {
		current, response.Progress = total, 100
	}
	imageLoaded := response.Loaded || response.Reused || response.Status == "succeeded"
	localProgress := clampPercent(response.Progress)
	if !imageLoaded && phase == "transferring" && total > 0 && current >= 0 {
		localProgress = clampPercent(int(current * 100 / total))
	}
	estimated := response.Estimated || phase == "loading"
	if phase == "loading" || imageLoaded {
		current, total = 0, 0
	}
	return ArtifactProgress{
		Phase:               phase,
		Progress:            localProgress,
		CurrentBytes:        current,
		TotalBytes:          total,
		SpeedBytesPerSecond: response.SpeedBytesPerSecond,
		ETASeconds:          response.ETASeconds,
		Estimated:           estimated,
		Message:             response.Message,
		TotalFiles:          1,
		CompletedFiles:      boolInt(imageLoaded),
		CurrentFile:         image.Name,
		CurrentFileIndex:    1,
		ImageLoaded:         imageLoaded,
		Files: []ArtifactFileProgress{{
			Role:            "runtime-image",
			Name:            image.Name,
			Status:          phase,
			DownloadedBytes: current,
			TotalBytes:      total,
			Progress:        localProgress,
		}},
	}
}

func clampPercent(value int) int {
	if value < 0 {
		return 0
	}
	if value > 100 {
		return 100
	}
	return value
}

func boolInt(value bool) int {
	if value {
		return 1
	}
	return 0
}

func (s *Server) listDevices(w http.ResponseWriter, r *http.Request) {
	userID := requestUserID(r)
	if userID == "" {
		writeError(w, http.StatusUnauthorized, errors.New("user identity is required"))
		return
	}
	devices, err := s.fetchDevices(r.Context(), userID)
	if err != nil {
		s.mu.RLock()
		devices = append([]Device(nil), s.devices[userID]...)
		s.mu.RUnlock()
		if len(devices) == 0 {
			writeError(w, http.StatusBadGateway, err)
			return
		}
	}
	s.refreshModelReady(r.Context(), devices, userID)
	s.mu.Lock()
	s.devices[userID] = append([]Device(nil), devices...)
	s.updateAccessibilityLocked(userID, devices)
	_ = s.flushLocked()
	s.mu.Unlock()
	writeJSON(w, http.StatusOK, devices)
}

func (s *Server) refreshModelReady(ctx context.Context, devices []Device, userID string) {
	if len(devices) == 0 {
		return
	}
	checkCtx, cancel := context.WithTimeout(ctx, 25*time.Second)
	defer cancel()
	var wait sync.WaitGroup
	for index := range devices {
		if !devices[index].Online {
			devices[index].ModelReady = s.hasSuccessfulDeployment(devices[index].SerialNumber, userID)
			continue
		}
		wait.Add(1)
		go func(index int) {
			defer wait.Done()
			rank := index % dsvRequiredDevices
			status, err := s.fetchDeviceModelStatus(checkCtx, devices[index].SerialNumber, userID, dsvDefaultModelProvider, false, rank)
			if err == nil {
				devices[index].ModelReady = status.Ready
				return
			}
			devices[index].ModelReady = s.hasSuccessfulDeployment(devices[index].SerialNumber, userID)
		}(index)
	}
	wait.Wait()
}

func (s *Server) hasSuccessfulDeployment(serialNumber, userID string) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, record := range s.records {
		if recordUsesSerial(record, serialNumber) && (record.Status == "succeeded" || record.Status == "stopped") && record.UserID == userID {
			return true
		}
	}
	return false
}

func (s *Server) requirements(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	userID := requestUserID(r)
	if userID == "" {
		writeError(w, http.StatusUnauthorized, errors.New("user identity is required"))
		return
	}
	serialNumber := strings.TrimSpace(r.URL.Query().Get("serialNumber"))
	if serialNumber == "" {
		writeError(w, http.StatusBadRequest, errors.New("serialNumber is required"))
		return
	}
	autoStart, autoStartErr := parseAutoStartQueryParam(r)
	if autoStartErr != nil {
		writeError(w, http.StatusBadRequest, autoStartErr)
		return
	}
	contextLength, contextErr := requestedContextLength(r)
	if contextErr != nil {
		writeError(w, http.StatusBadRequest, contextErr)
		return
	}
	status, err := s.fetchProcessStatus(r.Context(), serialNumber, userID)
	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{"requiresStop": false, "online": false, "error": err.Error(), "maxConcurrency": config.MaxConcurrency, "contextLength": contextLength})
		return
	}
	requiresStop, reasons := processRequiresStop(status)
	protected := protectedProcessIDs(status)
	if !autoStart {
		requiresStop = false
		reasons = nil
		protected = nil
	}
	response := map[string]any{
		"requiresStop":   requiresStop,
		"online":         true,
		"autoStart": autoStart,
		"reasons":        reasons,
		"maxConcurrency": config.MaxConcurrency,
		"contextLength":  contextLength,
	}
	if len(protected) > 0 {
		response["blocked"] = true
		response["requiresConfirmation"] = true
		response["protectedProcessIds"] = protected
		response["blockReasons"] = []string{"检测到受保护的模型服务，停止将中断现有请求"}
	}
	if resources, resourceErr := s.fetchDeviceResources(r.Context(), serialNumber, userID); resourceErr == nil {
		response["resources"] = resources
		if shortage, err := s.inspectDisk(r.Context(), userID, Device{SerialNumber: serialNumber}, resources); err != nil {
			response["resourceError"] = publicServiceText(err.Error())
		} else if shortage != nil {
			addDiskConfirmation(response, []deviceDiskShortage{*shortage}, nil)
		}
		if !autoStart {
			if resources.MemoryTotalBytes > 0 && resources.MemoryTotalBytes < dsvMinimumMemoryBytes {
				response["blocked"] = true
				response["memoryInsufficient"] = true
				response["insufficientMemory"] = true
				response["requiredMemoryBytes"] = dsvMinimumMemoryBytes
				response["resourceError"] = fmt.Sprintf("算力舱总内存不足：至少需要 %.0f GiB，当前 %.1f GiB", float64(dsvMinimumMemoryBytes)/(1<<30), float64(resources.MemoryTotalBytes)/(1<<30))
			}
		} else if resources.MemoryAvailableBytes < dsvMinimumMemoryBytes {
			if requiresStop {
				response["requiresConfirmation"] = true
				response["reasons"] = append(reasons, "可用统一内存不足，确认后停止现有模型释放内存并自动继续部署")
			}
			response["memoryInsufficient"] = true
			response["insufficientMemory"] = true
			response["requiredMemoryBytes"] = dsvMinimumMemoryBytes
			response["availableMemoryBytes"] = resources.MemoryAvailableBytes
			response["resourceError"] = fmt.Sprintf("可用统一内存不足：至少需要 %.0f GiB，当前 %.1f GiB", float64(dsvMinimumMemoryBytes)/(1<<30), float64(resources.MemoryAvailableBytes)/(1<<30))
		}
	} else {
		response["resourceError"] = "读取统一内存状态失败: " + resourceErr.Error()
	}
	writeJSON(w, http.StatusOK, response)
}

func (s *Server) fetchDeviceResources(ctx context.Context, serialNumber, userID string) (HostDeviceResources, error) {
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serialNumber)+"/resources"), nil, userID)
	if err != nil {
		return HostDeviceResources{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return HostDeviceResources{}, hostResponseError(resp.Status, body)
	}
	var resources HostDeviceResources
	if err := json.NewDecoder(resp.Body).Decode(&resources); err != nil {
		return HostDeviceResources{}, err
	}
	return resources, nil
}

func requestedContextLength(r *http.Request) (int, error) {
	value := strings.TrimSpace(r.URL.Query().Get("contextLength"))
	if value == "" {
		value = strings.TrimSpace(r.URL.Query().Get("maxModelLen"))
	}
	if value == "" {
		return dsvDefaultContextLength, nil
	}
	parsed, err := strconv.Atoi(value)
	if err != nil {
		return 0, errors.New("contextLength must be an integer")
	}
	if parsed < dsvMinContextLength || parsed > dsvMaxContextLength {
		return 0, fmt.Errorf("contextLength must be between %d and %d tokens", dsvMinContextLength, dsvMaxContextLength)
	}
	return parsed, nil
}

func normalizeDeploymentSettings(req deployRequest) (deploymentSettings, bool, error) {
	if value := parameterInt(req.Parameters, "contextLength"); req.ContextLength != 0 && value != 0 && req.ContextLength != value {
		return deploymentSettings{}, false, errors.New("contextLength disagrees with parameters.contextLength")
	}
	if value := parameterInt(req.Parameters, "concurrency"); req.Concurrency != 0 && value != 0 && req.Concurrency != value {
		return deploymentSettings{}, false, errors.New("concurrency disagrees with parameters.concurrency")
	}
	mode := config.DeploymentMode(strings.TrimSpace(req.Mode))
	if !mode.Valid() {
		return deploymentSettings{}, false, fmt.Errorf("mode must be %q or %q", config.ModeFixed, config.ModeCustom)
	}
	settings := deploymentSettings{
		Concurrency:   req.Concurrency,
		ContextLength: req.ContextLength,
		ModelProvider: parameterString(req.Parameters, "modelProvider"),
	}
	if settings.Concurrency == 0 {
		settings.Concurrency = parameterInt(req.Parameters, "concurrency")
	}
	if settings.ContextLength == 0 {
		settings.ContextLength = parameterInt(req.Parameters, "contextLength")
	}
	if settings.Concurrency == 0 {
		settings.Concurrency = req.MaxNumSeqs
	}
	if settings.ContextLength == 0 {
		settings.ContextLength = req.MaxModelLen
	}
	if settings.Concurrency == 0 {
		settings.Concurrency = dsvConcurrency
	}
	if settings.ContextLength == 0 {
		settings.ContextLength = dsvDefaultContextLength
	}
	var providerErr error
	settings.ModelProvider, providerErr = normalizeModelProvider(settings.ModelProvider)
	if providerErr != nil {
		return deploymentSettings{}, false, providerErr
	}
	if settings.Concurrency < config.MinConcurrency || settings.Concurrency > config.MaxConcurrency {
		return deploymentSettings{}, false, fmt.Errorf("concurrency must be between %d and %d", config.MinConcurrency, config.MaxConcurrency)
	}
	if settings.ContextLength < dsvMinContextLength || settings.ContextLength > dsvMaxContextLength {
		return deploymentSettings{}, false, fmt.Errorf("context length must be between %d and %d tokens", dsvMinContextLength, dsvMaxContextLength)
	}
	for key := range req.Parameters {
		if key != "concurrency" && key != "contextLength" && key != "modelProvider" {
			return deploymentSettings{}, false, fmt.Errorf("unsupported parameter %q", key)
		}
	}
	return settings, false, nil
}

func parameterString(parameters map[string]any, key string) string {
	value, ok := parameters[key]
	if !ok {
		return ""
	}
	text, _ := value.(string)
	return strings.TrimSpace(text)
}

func parameterInt(parameters map[string]any, key string) int {
	value, ok := parameters[key]
	if !ok {
		return 0
	}
	switch typed := value.(type) {
	case float64:
		return int(typed)
	case float32:
		return int(typed)
	case int:
		return typed
	case int64:
		return int(typed)
	case json.Number:
		parsed, _ := strconv.Atoi(string(typed))
		return parsed
	case string:
		parsed, _ := strconv.Atoi(strings.TrimSpace(typed))
		return parsed
	default:
		return 0
	}
}

func deploymentSerialNumbers(req deployRequest) ([]string, error) {
	values := req.SerialNumbers
	if len(values) == 0 && strings.TrimSpace(req.SerialNumber) != "" {
		values = []string{req.SerialNumber}
	}
	if len(values) == 0 {
		return nil, errors.New("serialNumber or serialNumbers is required")
	}
	serialNumbers := make([]string, 0, len(values))
	seen := make(map[string]struct{}, len(values))
	for _, value := range values {
		serialNumber := strings.TrimSpace(value)
		if serialNumber == "" {
			return nil, errors.New("serialNumbers cannot contain an empty value")
		}
		if _, exists := seen[serialNumber]; exists {
			return nil, fmt.Errorf("serial number %q is duplicated", serialNumber)
		}
		seen[serialNumber] = struct{}{}
		serialNumbers = append(serialNumbers, serialNumber)
	}
	return serialNumbers, nil
}

func (s *Server) resolveDeploymentDevices(ctx context.Context, userID string, serialNumbers []string) ([]Device, int, error) {
	devices := make([]Device, len(serialNumbers))
	missing := false
	for index, serialNumber := range serialNumbers {
		device, ok := s.findDevice(serialNumber, userID)
		if ok {
			devices[index] = device
			continue
		}
		missing = true
	}
	if missing {
		fetched, err := s.fetchDevices(ctx, userID)
		if err != nil {
			return nil, http.StatusBadGateway, fmt.Errorf("刷新已绑定算力舱失败: %w", err)
		}
		s.mu.Lock()
		s.devices[userID] = fetched
		s.mu.Unlock()
		for index, serialNumber := range serialNumbers {
			device, ok := s.findDevice(serialNumber, userID)
			if ok {
				devices[index] = device
			}
		}
	}
	for index, serialNumber := range serialNumbers {
		device := devices[index]
		if device.SerialNumber == "" {
			return nil, http.StatusNotFound, fmt.Errorf("算力舱 %s 未绑定或不受支持", serialNumber)
		}
		if !device.Online {
			return nil, http.StatusConflict, fmt.Errorf("算力舱 %s 当前离线", device.NameOrSerial())
		}
		if !isSupportedDevice(device.Model, device.TwModel) {
			return nil, http.StatusConflict, fmt.Errorf("算力舱 %s 不是受支持的 T5000", device.NameOrSerial())
		}
		if strings.TrimSpace(device.TwModel) == "" && !strings.Contains(strings.ToLower(device.Model), "t5000") {
			resources, err := s.fetchDeviceResources(ctx, serialNumber, userID)
			if err != nil {
				return nil, http.StatusBadGateway, fmt.Errorf("核验算力舱型号失败: %w", err)
			}
			if resources.MemoryTotalBytes < 120<<30 || resources.MemoryTotalBytes > 128<<30 {
				return nil, http.StatusConflict, fmt.Errorf("算力舱 %s 不是受支持的 128 GB T5000", device.NameOrSerial())
			}
		}
	}
	return devices, http.StatusOK, nil
}

func recordUsesSerial(record *DeploymentRecord, serialNumber string) bool {
	if record == nil {
		return false
	}
	if record.SerialNumber == serialNumber {
		return true
	}
	for _, candidate := range record.SerialNumbers {
		if candidate == serialNumber {
			return true
		}
	}
	return false
}

func sameSerialNumbers(left, right []string) bool {
	if len(left) != len(right) {
		return false
	}
	for index := range left {
		if left[index] != right[index] {
			return false
		}
	}
	return true
}

func (s *Server) reusableDeploymentLocked(userID string, serialNumbers []string) *DeploymentRecord {
	var candidate *DeploymentRecord
	for _, record := range s.records {
		if record.UserID != userID || !sameSerialNumbers(record.SerialNumbers, serialNumbers) ||
			(record.Status != "succeeded" && record.Status != "stopped") {
			continue
		}
		if _, running := s.cancelFuncs[record.ID]; running {
			continue
		}
		if candidate == nil || deploymentRecordTime(record).After(deploymentRecordTime(candidate)) {
			candidate = record
		}
	}
	return candidate
}

func (s *Server) activeDeploymentLocked(userID, serialNumber string) *DeploymentRecord {
	for _, record := range s.records {
		_, running := s.cancelFuncs[record.ID]
		if record.UserID == userID && recordUsesSerial(record, serialNumber) && (isDeploymentActive(record.Status) || running) {
			return record
		}
	}
	return nil
}

func isDeploymentActive(status string) bool {
	return status == "queued" || status == "deploying" || status == "starting"
}

func deploymentRecordTime(record *DeploymentRecord) time.Time {
	if record == nil {
		return time.Time{}
	}
	if !record.FinishedAt.IsZero() {
		return record.FinishedAt
	}
	return record.StartedAt
}

func newDeploymentRecord(id string, devices []Device, settings deploymentSettings, req deployRequest, userID string) *DeploymentRecord {
	record := &DeploymentRecord{ID: id}
	resetDeploymentRecord(record, devices, settings, req, userID)
	return record
}

func resetDeploymentRecord(record *DeploymentRecord, devices []Device, settings deploymentSettings, req deployRequest, userID string) {
	if record == nil || len(devices) != dsvRequiredDevices {
		return
	}
	id := record.ID
	deviceName := strings.TrimSpace(record.DeviceName)
	if deviceName == "" {
		names := make([]string, len(devices))
		for i, d := range devices {
			names[i] = d.NameOrSerial()
		}
		deviceName = strings.Join(names, " + ")
	}
	serialNumbers := make([]string, len(devices))
	accessible := true
	for index := range devices {
		serialNumbers[index] = devices[index].SerialNumber
		accessible = accessible && devices[index].Online
	}
	now := time.Now().UTC()
	*record = DeploymentRecord{
		ID:                  id,
		Benchmark:           req.Benchmark,
		ModelName:           config.PublicServiceName,
		ModelVersion:        config.Version,
		ModelVariant:        config.ModelVariant,
		ModelID:             config.PublicModelID,
		APIKey:              config.DefaultAPIKey,
		SerialNumber:        devices[0].SerialNumber,
		SerialNumbers:       serialNumbers,
		DeviceName:          deviceName,
		DeviceModel:         "T5000 x 4",
		Mode:                string(config.ModeFixed),
		MaxNumSeqs:          settings.Concurrency,
		Concurrency:         settings.Concurrency,
		ContextLength:       settings.ContextLength,
		ModelProvider:       settings.ModelProvider,
		MaxConcurrency:      config.MaxConcurrency,
		Image:               config.RuntimeImage,
		Status:              "queued",
		Stage:               "queued",
		Message:             "等待部署",
		StartedAt:           now,
		Progress:            0,
		Accessible:          accessible,
		Logs:                []DeploymentLog{{Timestamp: now, Message: "等待部署"}},
		AutoStart: boolPtr(effectiveAutoStartValue(req.AutoStart)), StopExisting:        req.StopExisting,
		StopProtected:       req.StopProtected,
		ProtectedProcessIDs: append([]string(nil), req.ProtectedProcessIDs...),
		UserID:              userID,
	}
}

func refreshDeploymentModelIdentity(record *DeploymentRecord) bool {
	if record == nil || record.ModelVariant != config.ModelVariant {
		return false
	}
	changed := record.ModelName != config.PublicServiceName ||
		record.ModelVersion != config.Version ||
		record.ModelID != config.PublicModelID ||
		record.APIKey != config.DefaultAPIKey
	record.ModelName = config.PublicServiceName
	record.ModelVersion = config.Version
	record.ModelID = config.PublicModelID
	record.APIKey = config.DefaultAPIKey
	return changed
}

func (s *Server) deployments(w http.ResponseWriter, r *http.Request) {
	userID := requestUserID(r)
	if userID == "" {
		writeError(w, http.StatusUnauthorized, errors.New("user identity is required"))
		return
	}
	switch r.Method {
	case http.MethodGet:
		s.mu.RLock()
		items := make([]DeploymentRecord, 0, len(s.records))
		for _, record := range s.records {
			if record.UserID == userID {
				items = append(items, cloneDeploymentRecord(record))
			}
		}
		s.mu.RUnlock()
		s.enrichResources(r.Context(), items, userID)
		sort.Slice(items, func(i, j int) bool { return items[i].StartedAt.After(items[j].StartedAt) })
		writeJSON(w, http.StatusOK, items)
	case http.MethodPost:
		var req deployRequest
		if err := decodeJSON(r, &req); err != nil {
			writeError(w, http.StatusBadRequest, err)
			return
		}
		settings, _, settingsErr := normalizeDeploymentSettings(req)
		if settingsErr != nil {
			writeError(w, http.StatusBadRequest, settingsErr)
			return
		}
		serialNumbers, err := deploymentSerialNumbers(req)
		if err != nil {
			writeError(w, http.StatusBadRequest, err)
			return
		}
		if len(serialNumbers) == 1 {
			s.mu.RLock()
			for _, record := range s.records {
				if record.UserID == userID && recordUsesSerial(record, serialNumbers[0]) && len(record.SerialNumbers) == dsvRequiredDevices && !isDeploymentActive(record.Status) {
					serialNumbers = append([]string(nil), record.SerialNumbers...)
					break
				}
			}
			s.mu.RUnlock()
		}
		if len(serialNumbers) != dsvRequiredDevices {
			writeError(w, http.StatusBadRequest, fmt.Errorf("GLM 5.3 TP4 部署必须选择恰好 %d 台 T5000 算力舱", dsvRequiredDevices))
			return
		}
		devices, statusCode, err := s.resolveDeploymentDevices(r.Context(), userID, serialNumbers)
		if err != nil {
			writeError(w, statusCode, err)
			return
		}
		s.deploymentStartMu.Lock()
		defer s.deploymentStartMu.Unlock()
		s.mu.RLock()
		for _, device := range devices {
			if s.activeDeploymentLocked(userID, device.SerialNumber) != nil {
				s.mu.RUnlock()
				writeError(w, http.StatusConflict, errors.New("算力舱已有部署任务"))
				return
			}
		}
		s.mu.RUnlock()
		if !s.checkAdmission(w, r, devices, userID, req) {
			return
		}

		s.mu.Lock()
		for _, device := range devices {
			if active := s.activeDeploymentLocked(userID, device.SerialNumber); active != nil {
				s.mu.Unlock()
				writeJSON(w, http.StatusConflict, map[string]any{
					"error":        "该算力舱已有部署任务正在进行，请等待完成后再调整参数",
					"deploymentId": active.ID,
				})
				return
			}
		}
		record := s.reusableDeploymentLocked(userID, serialNumbers)
		created := false
		var backup DeploymentRecord
		if record != nil {
			backup = cloneDeploymentRecord(record)
			resetDeploymentRecord(record, devices, settings, req, userID)
		} else {
			id, idErr := randomID()
			if idErr != nil {
				s.mu.Unlock()
				writeError(w, http.StatusInternalServerError, idErr)
				return
			}
			record = newDeploymentRecord(id, devices, settings, req, userID)
			s.records[id] = record
			created = true
		}
		if flushErr := s.flushLocked(); flushErr != nil {
			if created {
				delete(s.records, record.ID)
			} else {
				*record = backup
			}
			s.mu.Unlock()
			writeError(w, http.StatusInternalServerError, flushErr)
			return
		}
		responseRecord := cloneDeploymentRecord(record)
		s.queueDeploymentLocked(record.ID)
		s.mu.Unlock()
		writeJSON(w, http.StatusAccepted, responseRecord)
	default:
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
}

func (s *Server) deployment(w http.ResponseWriter, r *http.Request) {
	userID := requestUserID(r)
	if userID == "" {
		writeError(w, http.StatusUnauthorized, errors.New("user identity is required"))
		return
	}
	path := r.URL.Path
	if strings.HasPrefix(path, "/api/v1/deployments/") {
		path = strings.TrimPrefix(path, "/api/v1/deployments/")
	} else if strings.HasPrefix(path, "/api/deployments/") {
		path = strings.TrimPrefix(path, "/api/deployments/")
	}
	parts := strings.Split(strings.Trim(path, "/"), "/")
	id := parts[0]
	if id == "" {
		writeError(w, http.StatusBadRequest, errors.New("deployment id is required"))
		return
	}
	if len(parts) > 1 {
		if len(parts) != 2 || (parts[1] != "cancel" && parts[1] != "stop" && parts[1] != "pi-agent-config" && parts[1] != "retry" && parts[1] != "start" && parts[1] != "cleanup") {
			writeError(w, http.StatusNotFound, errors.New("deployment endpoint not found"))
			return
		}
		switch parts[1] {
		case "cleanup":
			s.resumeDeployment(w, r, id, userID, false, true)
		case "retry", "start":
			s.resumeDeployment(w, r, id, userID, parts[1] == "start")
		case "cancel":
			s.cancelDeployment(w, r, id, userID)
		case "stop":
			s.stopService(w, r, id, userID)
		case "pi-agent-config":
			s.piAgentConfig(w, r, id, userID)
		}
		return
	}
	if r.Method == http.MethodPatch {
		s.updateDeployment(w, r, id, userID)
		return
	}
	if r.Method == http.MethodDelete {
		s.deleteDeployment(w, r, id, userID)
		return
	}
	if r.Method != http.MethodGet {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	s.mu.RLock()
	record, ok := s.records[id]
	if ok && record.UserID != userID {
		ok = false
	}
	if ok {
		copyRecord := cloneDeploymentRecord(record)
		record = &copyRecord
	}
	s.mu.RUnlock()
	if !ok {
		writeError(w, http.StatusNotFound, errors.New("deployment not found"))
		return
	}
	items := []DeploymentRecord{*record}
	s.enrichResources(r.Context(), items, userID)
	writeJSON(w, http.StatusOK, items[0])
}

type deploymentUpdateRequest struct {
	DeviceName string `json:"deviceName"`
}

func (s *Server) updateDeployment(w http.ResponseWriter, r *http.Request, id, userID string) {
	var req deploymentUpdateRequest
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	name := strings.TrimSpace(req.DeviceName)
	if name == "" {
		writeError(w, http.StatusBadRequest, errors.New("device name must not be empty"))
		return
	}
	if len([]rune(name)) > 120 {
		writeError(w, http.StatusBadRequest, errors.New("device name is too long"))
		return
	}

	s.mu.Lock()
	record, ok := s.records[id]
	if !ok || record.UserID != userID {
		s.mu.Unlock()
		writeError(w, http.StatusNotFound, errors.New("deployment not found"))
		return
	}
	oldName := record.DeviceName
	record.DeviceName = name
	if err := s.flushLocked(); err != nil {
		record.DeviceName = oldName
		s.mu.Unlock()
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	copyRecord := cloneDeploymentRecord(record)
	s.mu.Unlock()
	writeJSON(w, http.StatusOK, copyRecord)
}

func (s *Server) deleteDeployment(w http.ResponseWriter, r *http.Request, id, userID string) {
	s.deploymentStartMu.Lock()
	defer s.deploymentStartMu.Unlock()
	s.mu.RLock()
	record, ok := s.records[id]
	if !ok || record.UserID != userID {
		s.mu.RUnlock()
		writeError(w, http.StatusNotFound, errors.New("deployment not found"))
		return
	}
	saved := cloneDeploymentRecord(record)
	for otherID, other := range s.records {
		if otherID == id || other.UserID != userID {
			continue
		}
		if other.Status != "succeeded" && other.Status != "stopped" && !isDeploymentActive(other.Status) {
			continue
		}
		for _, serial := range saved.SerialNumbers {
			if recordUsesSerial(other, serial) {
				s.mu.RUnlock()
				writeError(w, http.StatusConflict, errors.New("服务仍由另一条部署记录使用，请先处理该记录"))
				return
			}
		}
	}
	_, running := s.cancelFuncs[id]
	s.mu.RUnlock()
	if isDeploymentActive(saved.Status) || running {
		writeError(w, http.StatusConflict, errors.New("请先取消部署并等待任务退出后删除"))
		return
	}
	for rank, serial := range saved.SerialNumbers {
		if rank >= dsvRequiredDevices {
			break
		}
		service := serviceIDForRank(rank)
		response, err := s.doJSONWithClient(r.Context(), s.stopClient, http.MethodDelete, s.hostPath("/devices/"+url.PathEscape(serial)+"/services/"+url.PathEscape(service)), nil, userID)
		if err != nil {
			writeError(w, http.StatusBadGateway, err)
			return
		}
		body, _ := io.ReadAll(io.LimitReader(response.Body, 1<<20))
		response.Body.Close()
		if response.StatusCode < 200 || response.StatusCode >= 300 {
			failure := hostResponseError(response.Status, body)
			message := strings.ToLower(failure.Error())
			if !strings.Contains(message, "service directory not found") && !strings.Contains(message, "service direcory not found") {
				writeError(w, http.StatusBadGateway, failure)
				return
			}
		}
	}
	if filepath.Base(id) != id || strings.ContainsAny(id, "/\\\x00") {
		writeError(w, http.StatusBadRequest, errors.New("部署 ID 无效"))
		return
	}
	if err := os.Remove(filepath.Join(filepath.Dir(s.dataPath), piAgentConfigDirectory, id+"-models.json")); err != nil && !errors.Is(err, os.ErrNotExist) {
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	s.mu.Lock()
	delete(s.records, id)
	if err := s.flushLocked(); err != nil {
		s.records[id] = &saved
		s.mu.Unlock()
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	s.mu.Unlock()
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) cancelDeployment(w http.ResponseWriter, r *http.Request, id, userID string) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	s.mu.Lock()
	record, ok := s.records[id]
	if !ok || record.UserID != userID {
		s.mu.Unlock()
		writeError(w, http.StatusNotFound, errors.New("deployment not found"))
		return
	}
	if isDeploymentActive(record.Status) {
		record.Status = "canceled"
		record.Stage = "canceled"
		record.Message = "部署已中止"
		record.FinishedAt = time.Now().UTC()
		record.ElapsedSeconds = record.FinishedAt.Sub(record.StartedAt).Seconds()
		appendDeploymentLog(record)
		cancel := s.cancelFuncs[id]
		if err := s.flushLocked(); err != nil {
			s.mu.Unlock()
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		copyRecord := cloneDeploymentRecord(record)
		s.mu.Unlock()
		if cancel != nil {
			cancel()
		}
		writeJSON(w, http.StatusOK, copyRecord)
		return
	}
	copyRecord := cloneDeploymentRecord(record)
	s.mu.Unlock()
	writeJSON(w, http.StatusOK, copyRecord)
}

func (s *Server) stopService(w http.ResponseWriter, r *http.Request, id, userID string) {
	s.deploymentStartMu.Lock()
	defer s.deploymentStartMu.Unlock()
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	s.mu.Lock()
	record, ok := s.records[id]
	if !ok || record.UserID != userID {
		s.mu.Unlock()
		writeError(w, http.StatusNotFound, errors.New("deployment not found"))
		return
	}
	if record.Status != "succeeded" && record.Status != "stopped" {
		s.mu.Unlock()
		writeError(w, http.StatusConflict, errors.New("只有已启动的 AI 模型可以停止"))
		return
	}
	serialNumbers := append([]string(nil), record.SerialNumbers...)
	s.mu.Unlock()

	if len(serialNumbers) != dsvRequiredDevices {
		writeError(w, http.StatusConflict, errors.New("部署记录缺少四机拓扑信息"))
		return
	}
	if err := s.requireSelectiveProcessStop(r.Context(), userID); err != nil {
		writeError(w, http.StatusBadGateway, err)
		return
	}
	for index, serialNumber := range serialNumbers {
		svc := serviceIDForRank(index)
		if err := s.postHostJSONWithClient(r.Context(), s.stopClient, "/devices/"+url.PathEscape(serialNumber)+"/process/stop", ProcessStopRequest{PackageIDs: []string{svc}}, userID, nil); err != nil {
			writeError(w, http.StatusBadGateway, fmt.Errorf("停止第 %d 个 GLM-5.3 EXLR8 K4 TP4 节点失败: %w", index+1, err))
			return
		}
	}

	s.mu.Lock()
	if current, exists := s.records[id]; exists && current.UserID == userID {
		current.Status = "stopped"
		current.Stage = "stopped"
		current.Message = "AI 模型已停止，模型文件已保留"
		current.Accessible = true
		current.FinishedAt = time.Now().UTC()
		current.ElapsedSeconds = current.FinishedAt.Sub(current.StartedAt).Seconds()
		appendDeploymentLog(current)
		copyRecord := cloneDeploymentRecord(current)
		if err := s.flushLocked(); err != nil {
			s.mu.Unlock()
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		s.mu.Unlock()
		writeJSON(w, http.StatusOK, copyRecord)
		return
	}
	s.mu.Unlock()
	writeError(w, http.StatusNotFound, errors.New("deployment not found"))
}

func (s *Server) piAgentConfig(w http.ResponseWriter, r *http.Request, id, userID string) {
	if r.Method != http.MethodGet {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	s.mu.RLock()
	record, ok := s.records[id]
	if !ok || record.UserID != userID {
		s.mu.RUnlock()
		writeError(w, http.StatusNotFound, errors.New("deployment not found"))
		return
	}
	copyRecord := cloneDeploymentRecord(record)
	s.mu.RUnlock()
	if strings.TrimSpace(copyRecord.APIURL) == "" {
		writeError(w, http.StatusConflict, errors.New("部署完成后才能生成 Pi Agent 配置"))
		return
	}
	generated := copyRecord.PiAgentConfigReady
	if !generated {
		if err := s.persistPiAgentConfig(copyRecord); err == nil {
			generated = true
			s.updateRecord(id, func(record *DeploymentRecord) {
				record.PiAgentConfigPath = piAgentConfigTarget
				record.PiAgentConfigReady = true
			})
		}
	}
	writeJSON(w, http.StatusOK, PiAgentConfigResponse{Path: piAgentConfigTarget, Config: piAgentConfigData(copyRecord), Generated: generated})
}

func piAgentConfigData(record DeploymentRecord) map[string]any {
	contextLength := record.ContextLength
	if contextLength < dsvMinContextLength || contextLength > dsvMaxContextLength {
		contextLength = dsvDefaultContextLength
	}
	return map[string]any{
		"providers": map[string]any{
			"glm-53-exlr8-k4-tp4": map[string]any{
				"baseUrl": record.APIURL,
				"api":     "openai-completions",
				"apiKey":  config.DefaultAPIKey,
				"compat": map[string]any{
					"supportsStore":           false,
					"supportsDeveloperRole":   false,
					"supportsReasoningEffort": true,
					"maxTokensField":          "max_tokens",
				},
				"models": []any{map[string]any{
					"id":        config.PublicModelID,
					"name":      config.PublicServiceName,
					"reasoning": true,
					"thinkingLevelMap": map[string]any{
						"off": "none", "minimal": "low", "low": "low", "medium": "high",
						"high": "high", "xhigh": "max", "max": "max",
					},
					"input":         []string{"text"},
					"contextWindow": contextLength,
					"maxTokens":     min(contextLength, config.DefaultMaxOutputTokens),
					"cost":          map[string]any{"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
				}},
			},
		},
	}
}

func (s *Server) persistPiAgentConfig(record DeploymentRecord) error {
	if strings.TrimSpace(record.ID) == "" || strings.TrimSpace(record.APIURL) == "" {
		return errors.New("Pi Agent 配置缺少部署 ID 或 API 地址")
	}
	if filepath.Base(record.ID) != record.ID || strings.ContainsAny(record.ID, "/\\\x00") {
		return errors.New("部署 ID 无效")
	}
	directory := filepath.Join(filepath.Dir(s.dataPath), piAgentConfigDirectory)
	if err := os.MkdirAll(directory, 0o755); err != nil {
		return fmt.Errorf("创建 Pi Agent 配置目录: %w", err)
	}
	contents, err := json.MarshalIndent(piAgentConfigData(record), "", "  ")
	if err != nil {
		return fmt.Errorf("编码 Pi Agent 配置: %w", err)
	}
	contents = append(contents, '\n')
	temporary, err := os.CreateTemp(directory, ".models-*.json")
	if err != nil {
		return fmt.Errorf("创建 Pi Agent 配置临时文件: %w", err)
	}
	temporaryName := temporary.Name()
	defer os.Remove(temporaryName)
	if err := temporary.Chmod(0o600); err != nil {
		_ = temporary.Close()
		return fmt.Errorf("设置 Pi Agent 配置权限: %w", err)
	}
	if _, err := temporary.Write(contents); err != nil {
		_ = temporary.Close()
		return fmt.Errorf("写入 Pi Agent 配置: %w", err)
	}
	if err := temporary.Sync(); err != nil {
		_ = temporary.Close()
		return fmt.Errorf("同步 Pi Agent 配置: %w", err)
	}
	if err := temporary.Close(); err != nil {
		return fmt.Errorf("关闭 Pi Agent 配置: %w", err)
	}
	target := filepath.Join(directory, record.ID+"-models.json")
	if err := os.Rename(temporaryName, target); err != nil {
		return fmt.Errorf("保存 Pi Agent 配置: %w", err)
	}
	return nil
}

func (s *Server) static(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		w.WriteHeader(http.StatusNotFound)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	_, _ = w.Write(indexHTML)
}

func (s *Server) queueDeploymentLocked(id string) {
	select {
	case <-s.stop:
		return
	default:
	}
	ctx, cancel := context.WithTimeout(context.Background(), deploymentTimeout)
	s.cancelFuncs[id] = cancel
	s.deploymentWG.Add(1)
	go func() {
		defer s.deploymentWG.Done()
		s.runDeploymentContext(id, ctx, cancel)
	}()
}

func (s *Server) runDeployment(id string) {
	ctx, cancel := context.WithTimeout(context.Background(), deploymentTimeout)
	s.runDeploymentContext(id, ctx, cancel)
}

func (s *Server) runDeploymentContext(id string, ctx context.Context, cancel context.CancelFunc) {
	s.mu.Lock()
	record, ok := s.records[id]
	if !ok || record.Status == "canceled" {
		delete(s.cancelFuncs, id)
		s.mu.Unlock()
		cancel()
		return
	}
	recordValue := cloneDeploymentRecord(record)
	s.cancelFuncs[id] = cancel
	s.mu.Unlock()
	defer func() {
		cancel()
		s.mu.Lock()
		delete(s.cancelFuncs, id)
		s.mu.Unlock()
	}()
	if len(recordValue.SerialNumbers) != dsvRequiredDevices {
		s.finishRecord(id, "failed", "failed", "部署失败", "部署记录缺少四机拓扑信息", "")
		return
	}
	devices := make([]Device, dsvRequiredDevices)
	for index, serialNumber := range recordValue.SerialNumbers {
		device, found := s.findDevice(serialNumber, recordValue.UserID)
		if !found || !device.Online || strings.TrimSpace(device.IP) == "" {
			s.finishRecord(id, "failed", "failed", "部署失败", fmt.Sprintf("第 %d 台算力舱离线或缺少 LAN IP", index+1), "")
			return
		}
		devices[index] = device
	}

	s.updateRecord(id, func(record *DeploymentRecord) {
		record.Status, record.Stage, record.Message, record.Progress = "deploying", "checking", "检查四台算力舱环境", 5
		if recordValue.RestartOnly {
			record.Status = "starting"
		}
		record.PhaseProgress, record.CurrentBytes, record.TotalBytes = 100, 0, 0
		record.SpeedBytesPerSecond, record.ETASeconds, record.Estimated = 0, 0, false
	})

	provider, err := normalizeModelProvider(recordValue.ModelProvider)
	if err != nil {
		s.finishRecord(id, "failed", "failed", "部署失败", err.Error(), "")
		return
	}

	// Step 1 (§7.1 & §7.2): Complete 4-node runtime image + model snapshot preparation
	// barrier BEFORE stopping any running service on any node!
	deviceModelRoots := make([]string, dsvRequiredDevices)
	restartCached := recordValue.RestartOnly
	if restartCached {
		for i, device := range devices {
			ready, err := s.preflightRuntimeImage(ctx, device.SerialNumber, recordValue.UserID, runtimeImageDescriptor())
			if err != nil {
				s.finishRecord(id, "failed", "failed", "启动失败", err.Error(), "")
				return
			}
			if !ready {
				restartCached = false
				break
			}
			s.updateRecord(id, func(record *DeploymentRecord) {
				record.Stage, record.Message = "checking", fmt.Sprintf("校验第 %d/%d 台算力舱已缓存的模型分片", i+1, len(devices))
				record.PhaseProgress, record.Estimated = 0, true
			})
			status, err := s.fetchDeviceModelStatus(ctx, device.SerialNumber, recordValue.UserID, provider, true, i)
			if err != nil {
				s.finishRecord(id, "failed", "failed", "启动失败", err.Error(), "")
				return
			}
			if !status.Ready {
				restartCached = false
				break
			}
			deviceModelRoots[i] = status.Root
		}
	}

	if !restartCached {
		imageReady := make([]bool, len(devices))
		allImagesReady := true
		for i, device := range devices {
			ready, err := s.preflightRuntimeImage(ctx, device.SerialNumber, recordValue.UserID, runtimeImageDescriptor())
			if err != nil {
				s.finishRecord(id, "failed", "failed", "部署失败", err.Error(), "")
				return
			}
			imageReady[i] = ready
			allImagesReady = allImagesReady && ready
		}
		deviceModelStatus := make([]ArtifactStatus, len(devices))
		deviceModelErrs := make([]error, len(devices))
		s.updateRecord(id, func(record *DeploymentRecord) {
			record.Stage, record.Message = "checking", "并行校验四台算力舱已缓存的模型分片"
			record.PhaseProgress, record.Estimated = 0, true
		})
		var modelCheckWG sync.WaitGroup
		for index, device := range devices {
			modelCheckWG.Add(1)
			go func(index int, serial string) {
				defer modelCheckWG.Done()
				deviceModelStatus[index], deviceModelErrs[index] = s.fetchDeviceModelStatus(ctx, serial, recordValue.UserID, provider, true, index)
			}(index, device.SerialNumber)
		}
		modelCheckWG.Wait()
		includeModels := false
		for index, statusErr := range deviceModelErrs {
			if statusErr != nil {
				s.finishRecord(id, "failed", "failed", "部署失败", fmt.Sprintf("检查第 %d 台算力舱模型缓存失败: %v", index+1, statusErr), "")
				return
			}
			includeModels = includeModels || !deviceModelStatus[index].Ready
		}
		downloadMessage := "校验网盘中的运行镜像归档"
		if includeModels {
			downloadMessage = "从所选模型源下载权重分片与运行镜像到网盘"
		}
		s.updateRecord(id, func(record *DeploymentRecord) {
			record.Stage, record.Message, record.Progress = "downloading", downloadMessage, 10
			record.PhaseProgress, record.CurrentBytes, record.TotalBytes = 0, 0, 0
			record.SpeedBytesPerSecond, record.ETASeconds, record.Estimated = 0, 0, false
		})
		networkStatus, err := s.prepareNetworkArtifacts(ctx, recordValue.UserID, provider, includeModels, !allImagesReady, func(progress ArtifactProgress) {
			progress = normalizeArtifactProgressForDeployment(progress, runtimeImageDescriptor())
			s.updateRecord(id, func(record *DeploymentRecord) {
				record.Stage, record.Message = deploymentProgressStageMessage(progress)
				record.Progress = deploymentAggregateProgress(progress)
				record.PhaseProgress = phaseProgressPercent(progress)
				record.CurrentBytes, record.TotalBytes = progress.CurrentBytes, progress.TotalBytes
				record.SpeedBytesPerSecond, record.ETASeconds = progress.SpeedBytesPerSecond, progress.ETASeconds
				record.Estimated = progress.Estimated
				record.TotalFiles, record.CompletedFiles = progress.TotalFiles, progress.CompletedFiles
				record.CurrentFile, record.CurrentFileIndex = progress.CurrentFile, progress.CurrentFileIndex
				record.Files = append([]ArtifactFileProgress(nil), progress.Files...)
			})
		}, deviceModelStatus...)
		if err != nil {
			s.finishRecord(id, "failed", "failed", "部署失败", "准备网盘模型制品失败: "+err.Error(), "")
			return
		}
		image := runtimeImageDescriptor()
		deviceTransferBytes := make([]int64, len(devices))
		deviceTransferFiles := make([]int, len(devices))
		totalDeviceBytes := int64(0)
		for index := range devices {
			if !imageReady[index] {
				deviceTransferBytes[index] = image.Size
				deviceTransferFiles[index] = 1
			}
			missing, bytes, missingErr := missingModelArtifactsForRanks(provider, []int{index}, deviceModelStatus[index])
			if missingErr != nil {
				s.finishRecord(id, "failed", "failed", "部署失败", missingErr.Error(), "")
				return
			}
			deviceTransferBytes[index] += bytes
			deviceTransferFiles[index] += modelArtifactFileCount(missing)
			totalDeviceBytes += deviceTransferBytes[index]
		}
		completedDeviceBytes := int64(0)
		for deviceIndex, device := range devices {
			perDeviceBytes := deviceTransferBytes[deviceIndex]
			transferFileTotal := deviceTransferFiles[deviceIndex]
			updateTransfer := func(deviceBytes int64, currentFile string, fileIndex, fileTotal int, message string) {
				if deviceBytes < 0 {
					deviceBytes = 0
				}
				if deviceBytes > perDeviceBytes {
					deviceBytes = perDeviceBytes
				}
				completed := completedDeviceBytes + deviceBytes
				clusterProgress := 100
				if totalDeviceBytes > 0 {
					clusterProgress = int(completed * 100 / totalDeviceBytes)
				}
				s.updateRecord(id, func(record *DeploymentRecord) {
					record.Stage, record.Message = "transferring", message
					record.Progress = progressRange(progressTransferStart, progressServicePullStart-progressTransferStart, clusterProgress)
					record.PhaseProgress = clusterProgress
					record.CurrentBytes, record.TotalBytes = completed, totalDeviceBytes
					record.SpeedBytesPerSecond, record.ETASeconds, record.Estimated = 0, 0, false
					record.CurrentFile, record.CurrentFileIndex, record.TotalFiles = currentFile, fileIndex, fileTotal
				})
			}
			if !imageReady[deviceIndex] {
				if err := s.loadPreparedRuntimeImage(ctx, device.SerialNumber, recordValue.UserID, image, func(progress ArtifactProgress) {
					current := progress.CurrentBytes
					if progress.ImageLoaded || strings.EqualFold(progress.Phase, "succeeded") || strings.EqualFold(progress.Phase, "completed") {
						current = image.Size
					}
					updateTransfer(current, image.Name, 1, transferFileTotal, fmt.Sprintf("向第 %d/%d 台算力舱传输并导入运行镜像", deviceIndex+1, dsvRequiredDevices))
				}); err != nil {
					s.finishRecord(id, "failed", "failed", "部署失败", fmt.Sprintf("向第 %d 台算力舱传输运行镜像失败: %v", deviceIndex+1, err), "")
					return
				}
			}
			modelStatus := deviceModelStatus[deviceIndex]
			if !modelStatus.Ready {
				modelStatus, err = s.prepareDeviceModels(ctx, device.SerialNumber, recordValue.UserID, provider, networkStatus.Root, func(current, _ int64, fileIndex, fileTotal int, file ArtifactFile) {
					imageBytes := int64(0)
					imageFiles := 0
					if !imageReady[deviceIndex] {
						imageBytes = image.Size
						imageFiles = 1
					}
					updateTransfer(imageBytes+current, file.Name, fileIndex+imageFiles, fileTotal+imageFiles, fmt.Sprintf("向第 %d/%d 台算力舱传输模型分片", deviceIndex+1, dsvRequiredDevices))
				}, deviceIndex)
				if err != nil {
					s.finishRecord(id, "failed", "failed", "部署失败", fmt.Sprintf("准备第 %d 台算力舱模型缓存失败: %v", deviceIndex+1, err), "")
					return
				}
			}
			deviceModelRoots[deviceIndex] = modelStatus.Root
			updateTransfer(perDeviceBytes, "", transferFileTotal, transferFileTotal, fmt.Sprintf("第 %d/%d 台算力舱模型制品已就绪", deviceIndex+1, dsvRequiredDevices))
			completedDeviceBytes += perDeviceBytes
		}
	}

	// Step 2 (§7.1 & §7.2): Acquire 4-node switch lock and stop authorized conflicting
	// services across all 4 nodes (also releasing any /dev/mgbe_zc holders!).
	if !effectiveAutoStartValue(recordValue.AutoStart) {
		apiURL := fmt.Sprintf("http://%s:%d/v1", devices[0].IP, glmAPIPort)
		s.updateRecord(id, func(record *DeploymentRecord) {
			now := time.Now().UTC()
			record.Status, record.Stage, record.Message = "stopped", "stopped", "模型已下载部署完成（未启动）"
			record.Progress, record.PhaseProgress = 100, 100
			record.CurrentBytes, record.TotalBytes, record.SpeedBytesPerSecond, record.ETASeconds = 0, 0, 0, 0
			record.Estimated = false
			record.APIURL, record.Accessible, record.Error = apiURL, false, ""
			record.FinishedAt = now
			record.ElapsedSeconds = now.Sub(record.StartedAt).Seconds()
			record.Logs = append(record.Logs, DeploymentLog{Timestamp: now, Message: "多机模型权重与运行环境已就绪，保持已停止状态"})
		})
		return
	}
	releaseSwitch, err := s.acquireDeviceSwitch(ctx, devices)
	if err != nil {
		s.finishRecord(id, "failed", "failed", "部署已中断", err.Error(), "")
		return
	}
	defer releaseSwitch()

	if err := s.ensureDeploymentResources(ctx, devices, recordValue, func(message string) {
		s.updateRecord(id, func(record *DeploymentRecord) {
			record.Stage, record.Message, record.Progress = "stopping", message, 68
			record.Estimated, record.PhaseProgress = false, 0
			appendDeploymentLogText(record, message)
		})
	}); err != nil {
		s.finishRecord(id, "failed", "failed", "部署失败", err.Error(), "")
		return
	}

	// Step 3: Automatically heal Problem 1 (NO-CARRIER FEC mismatch + lzc_mgbe_zc reload)
	// and Problem 2 (/24 optical subnets, stale low-MTU /32 routes, ARP flux sysctls),
	// then verify all 48 directed jumbo/TCP paths + TMR zero-copy readiness!
	network, err := s.prepareOpticalNetwork(ctx, devices, recordValue.UserID, func(message string) {
		s.updateRecord(id, func(record *DeploymentRecord) {
			record.Stage, record.Message, record.Progress = "checking_network", message, 68
			record.PhaseProgress = 0
			appendDeploymentLogText(record, message)
		})
	})
	if err != nil {
		s.finishRecord(id, "failed", "failed", "部署失败", err.Error(), "")
		return
	}
	s.updateRecord(id, func(record *DeploymentRecord) { record.OpticalNetwork = &network })

	// Step 4: Render per-rank Compose files & restore runtime caches if available.
	fleetCtrl := strings.Join(network.FleetCtrlIPs[:], ",")
	var composes [4][]byte
	var cacheRequests [4]CacheExportRequest
	for rank := 0; rank < dsvRequiredDevices; rank++ {
		composes[rank], err = composeForNode(
			rank,
			recordValue.Concurrency,
			recordValue.ContextLength,
			deviceModelRoots[rank],
			provider,
			devices[0].IP,
			fleetCtrl,
			network.DriverSignatures[rank],
			network.HardwareSignatures[rank],
		)
		if err != nil {
			s.finishRecord(id, "failed", "failed", "部署失败", err.Error(), "")
			return
		}
		cacheRequests[rank] = cacheRequestForCompose(composes[rank], rank)
	}

	cacheRestored := make([]bool, dsvRequiredDevices)
	cacheCaps, cacheCapsErr := s.fetchHostCapabilities(ctx, recordValue.UserID)
	if cacheCapsErr == nil && cacheCaps.Capabilities["cacheLookup"] && cacheCaps.Capabilities["cacheRestore"] {
		for rank, device := range devices {
			s.updateRecord(id, func(record *DeploymentRecord) {
				record.Stage = "restoring_cache"
				record.Message = fmt.Sprintf("检查并恢复第 %d/%d 台算力舱编译缓存", rank+1, dsvRequiredDevices)
				record.Progress = 68
				record.PhaseProgress = 0
			})
			restored, restoreErr := s.restoreRuntimeCache(ctx, recordValue.UserID, device.SerialNumber, cacheRequests[rank])
			cacheRestored[rank] = restored
			if restoreErr != nil {
				s.updateRecord(id, func(record *DeploymentRecord) {
					appendDeploymentLogText(record, "编译缓存未恢复，将使用独立冷缓存: "+restoreErr.Error())
				})
			}
			composes[rank] = composeWithRestoredCache(composes[rank], cacheRequests[rank], cacheRestored[rank])
		}
	}

	// Step 5: Launch worker ranks 3, 2, 1 first, then primary rank 0.
	serviceStarted := time.Now()
	ownedStarts := map[string]string{}
	for _, workerRank := range []int{3, 2, 1} {
		if err := ctx.Err(); err != nil {
			s.stopFailedServices(recordValue.UserID, devices, ownedStarts)
			s.finishRecord(id, "failed", "failed", "部署已中断", err.Error(), "")
			return
		}
		s.updateRecord(id, func(record *DeploymentRecord) {
			record.Stage = "starting"
			record.Message = fmt.Sprintf("启动工作节点 rank %d (%s)", workerRank, devices[workerRank].NameOrSerial())
			record.Progress = 69 + (3 - workerRank)
			record.PhaseProgress = 0
			record.CurrentBytes, record.TotalBytes, record.SpeedBytesPerSecond, record.ETASeconds = 0, 0, 0, 0
			record.Estimated = false
		})
		ownedStarts[devices[workerRank].SerialNumber] = config.WorkerServiceName
		if err := s.deployServiceWithProgress(ctx, devices[workerRank].SerialNumber, recordValue.UserID, DeployServiceRequest{
			ServiceID:     config.WorkerServiceName,
			Compose:       string(composes[workerRank]),
			ForceRecreate: false,
			DirOverWrite:  true,
			ExtraEnv:      map[string]string{},
		}, nil); err != nil {
			failure := s.serviceStartFailureDetail(devices[workerRank].SerialNumber, recordValue.UserID, config.WorkerServiceName, serviceStarted, err)
			s.stopFailedServices(recordValue.UserID, devices, ownedStarts)
			s.finishRecord(id, "failed", "failed", "部署失败", fmt.Sprintf("启动工作节点 rank %d 失败: %s", workerRank, failure), "")
			return
		}
		if err := s.confirmServiceDeployment(ctx, devices[workerRank].SerialNumber, recordValue.UserID, config.WorkerServiceName); err != nil {
			s.stopFailedServices(recordValue.UserID, devices, ownedStarts)
			s.finishRecord(id, "failed", "failed", "部署失败", fmt.Sprintf("主程序未确认工作节点 rank %d 启动完成: %v", workerRank, err), "")
			return
		}
	}

	s.updateRecord(id, func(record *DeploymentRecord) {
		record.Stage, record.Message, record.Progress, record.PhaseProgress = "starting", "三个工作节点已就绪，启动主节点 rank 0 与多模态服务", 72, 0
	})
	applyServiceProgress := func(serviceProgress HostServiceDeployStatus) {
		stage, message, progress, phaseProgress := deploymentServiceStageMessage(serviceProgress)
		serviceProgress.Stage = stage
		serviceProgress.Message = message
		serviceProgress.Progress = progress
		serviceProgress.PhaseProgress = phaseProgress
		serviceProgress.AggregateProgress = true
		serviceProgress.Estimated = serviceProgress.Estimated || serviceProgress.Total <= 0 || serviceProgress.Current < 0 || serviceProgress.Status == "estimated"
		s.updateRecord(id, func(record *DeploymentRecord) {
			record.Stage, record.Message, record.Progress, record.PhaseProgress = serviceProgress.Stage, serviceProgress.Message, serviceProgress.Progress, serviceProgress.PhaseProgress
			record.CurrentBytes, record.TotalBytes = serviceProgress.Current, serviceProgress.Total
			record.SpeedBytesPerSecond, record.ETASeconds = 0, 0
			record.Estimated = serviceProgress.Estimated
		})
	}
	startupSequencer := newStartupPhaseSequencer(ctx, applyServiceProgress)
	initialStartup := startupPhaseStatus("starting", 0)
	initialStartup.ServiceID = config.DefaultServiceName
	startupSequencer.Publish(initialStartup)

	if err := ctx.Err(); err != nil {
		s.stopFailedServices(recordValue.UserID, devices, ownedStarts)
		s.finishRecord(id, "failed", "failed", "部署已中断", err.Error(), "")
		return
	}
	ownedStarts[devices[0].SerialNumber] = config.DefaultServiceName
	if err := s.deployServiceWithProgress(ctx, devices[0].SerialNumber, recordValue.UserID, DeployServiceRequest{
		ServiceID:     config.DefaultServiceName,
		Compose:       string(composes[0]),
		ForceRecreate: false,
		DirOverWrite:  true,
		ExtraEnv:      map[string]string{},
	}, startupSequencer.Publish); err != nil {
		failure := s.serviceStartFailureDetail(devices[0].SerialNumber, recordValue.UserID, config.DefaultServiceName, serviceStarted, err)
		s.stopFailedServices(recordValue.UserID, devices, ownedStarts)
		s.finishRecord(id, "failed", "failed", "部署失败", "启动主节点失败: "+failure, "")
		return
	}
	if err := s.confirmServiceDeployment(ctx, devices[0].SerialNumber, recordValue.UserID, config.DefaultServiceName); err != nil {
		s.stopFailedServices(recordValue.UserID, devices, ownedStarts)
		s.finishRecord(id, "failed", "failed", "部署失败", "主程序未确认主节点启动完成: "+err.Error(), "")
		return
	}

	apiURL := fmt.Sprintf("http://%s:%d/v1", devices[0].IP, glmAPIPort)
	if err := s.waitHealthyWithProgress(ctx, devices[0].SerialNumber, recordValue.UserID, recordValue.ContextLength, func(elapsed time.Duration) {
		_ = elapsed
		phase, message, progress, phaseProgress := estimatedServiceProgress(time.Since(serviceStarted))
		startupSequencer.Publish(HostServiceDeployStatus{
			ServiceID:         config.DefaultServiceName,
			Stage:             phase,
			Status:            "estimated",
			Progress:          progress,
			PhaseProgress:     phaseProgress,
			AggregateProgress: true,
			Estimated:         true,
			Message:           message,
		})
	}); err != nil {
		s.stopFailedServices(recordValue.UserID, devices, ownedStarts)
		s.finishRecord(id, "failed", "failed", "部署失败", "模型服务健康检查失败: "+err.Error(), apiURL)
		return
	}
	startupSequencer.Finish()

	if cacheCapsErr == nil && cacheCaps.Capabilities["cacheExport"] {
		for rank, device := range devices {
			if cacheRestored[rank] {
				continue
			}
			s.updateRecord(id, func(record *DeploymentRecord) {
				record.Stage = "exporting_cache"
				record.Message = fmt.Sprintf("模型已就绪，保存第 %d/%d 台编译缓存到网盘", rank+1, dsvRequiredDevices)
				record.Progress = 99
				record.PhaseProgress = 0
				record.Estimated = true
			})
			if err := s.exportRuntimeCache(ctx, recordValue.UserID, device.SerialNumber, cacheRequests[rank]); err != nil {
				s.updateRecord(id, func(record *DeploymentRecord) {
					appendDeploymentLogText(record, "编译缓存保存失败，不影响模型使用: "+err.Error())
				})
			}
		}
	}
	if ctx.Err() != nil {
		s.stopFailedServices(recordValue.UserID, devices, ownedStarts)
		s.finishRecord(id, "failed", "failed", "部署已中断", ctx.Err().Error(), apiURL)
		return
	}
	s.updateRecord(id, func(record *DeploymentRecord) {
		keys := make(map[string]string, dsvRequiredDevices)
		for rank, device := range devices {
			keys[device.SerialNumber] = preparedCacheKey(composes[rank])
		}
		record.PreparedCacheKeys = keys
	})
	s.completeRecord(id, apiURL)
}

func (s *Server) confirmServiceDeployment(ctx context.Context, serialNumber, userID, serviceID string) error {
	status, err := s.fetchServiceDeployProgress(ctx, serialNumber, userID, serviceID)
	if err != nil {
		return err
	}
	stage := strings.ToLower(strings.TrimSpace(status.Stage))
	state := strings.ToLower(strings.TrimSpace(status.Status))
	if stage == "failed" || state == "failed" || state == "error" {
		if strings.TrimSpace(status.Error) != "" {
			return errors.New(publicServiceText(status.Error))
		}
		return errors.New("服务启动失败")
	}
	if stage != "completed" && stage != "ready" && stage != "succeeded" && state != "complete" && state != "completed" && state != "succeeded" {
		return fmt.Errorf("服务状态尚未完成: stage=%s status=%s", status.Stage, status.Status)
	}
	return nil
}

func (s *Server) stopFailedServices(userID string, devices []Device, ownedStarts map[string]string) {
	for index, device := range devices {
		if index >= dsvRequiredDevices {
			break
		}
		svc := serviceIDForRank(index)
		if ownedStarts[device.SerialNumber] != svc {
			continue
		}
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		if s.requireSelectiveProcessStop(ctx, userID) == nil {
			_ = s.postHostJSONWithClient(ctx, s.stopClient, "/devices/"+url.PathEscape(device.SerialNumber)+"/process/stop", ProcessStopRequest{PackageIDs: []string{svc}}, userID, nil)
		}
		cancel()
	}
}

func (s *Server) completeRecord(id, apiURL string) {
	s.mu.RLock()
	staged := DeploymentRecord{ID: id, APIURL: apiURL}
	if existing, ok := s.records[id]; ok {
		staged = cloneDeploymentRecord(existing)
		staged.APIURL = apiURL
	}
	s.mu.RUnlock()
	configErr := s.persistPiAgentConfig(staged)
	s.updateRecord(id, func(record *DeploymentRecord) {
		record.Status, record.Stage, record.Message, record.Progress = "succeeded", "ready", "部署成功", 100
		record.PhaseProgress = 100
		record.CurrentBytes, record.TotalBytes, record.SpeedBytesPerSecond, record.ETASeconds = 0, 0, 0, 0
		record.Estimated = false
		record.APIURL, record.Accessible = apiURL, true
		record.PiAgentConfigPath = piAgentConfigTarget
		record.PiAgentConfigReady = configErr == nil
		record.FinishedAt = time.Now().UTC()
		record.ElapsedSeconds = record.FinishedAt.Sub(record.StartedAt).Seconds()
		if configErr != nil {
			appendDeploymentLogText(record, "Pi Agent 配置文件自动生成失败: "+configErr.Error())
		}
	})
}

func deploymentAggregateProgress(progress ArtifactProgress) int {
	p := phaseProgressPercent(progress)
	switch strings.ToLower(strings.TrimSpace(progress.Phase)) {
	case "checking":
		return progressRange(progressCheckStart, progressCheckSpan, p)
	case "stopping":
		return progressRange(progressStopStart, progressStopSpan, p)
	case "queued":
		return progressDownloadStart
	case "downloading", "":
		return progressRange(progressDownloadStart, progressDownloadSpan, p)
	case "verifying":
		return progressRange(progressVerifyStart, progressVerifySpan, p)
	case "transferring":
		return progressRange(progressTransferStart, progressTransferSpan, p)
	case "loading":
		return progressRange(progressImageLoadStart, progressImageLoadSpan, p)
	case "completed", "succeeded", "downloaded":
		if progress.ImageLoaded {
			return progressImageLoadStart + progressImageLoadSpan
		}
		return progressTransferStart
	case "pulling", "prepare":
		return progressRange(progressServicePullStart, progressServicePullSpan, p)
	case "starting", "deploying":
		return progressRange(progressServiceStart, progressServiceStartSpan, p)
	case "downloading_model":
		return progressRange(progressModelStart, progressModelSpan, p)
	case "verifying_model":
		return progressRange(progressModelVerifyStart, progressModelVerifySpan, p)
	case "loading_weights":
		return progressRange(progressWeightsStart, progressWeightsSpan, p)
	case "initializing_kv":
		return progressRange(progressKVStart, progressKVSpan, p)
	case "compiling_kernels":
		return progressRange(progressKernelStart, progressKernelSpan, p)
	case "health_check", "waiting":
		return progressRange(progressHealthStart, progressHealthSpan, p)
	case "failed", "canceled":
		return clampPercent(progress.Progress)
	default:
		return clampPercent(progress.Progress)
	}
}

func normalizeArtifactProgressForDeployment(progress ArtifactProgress, image RuntimeImageDescriptor) ArtifactProgress {
	phase := strings.ToLower(strings.TrimSpace(progress.Phase))
	switch {
	case progress.ImageLoaded && (phase == "completed" || phase == "succeeded"):
		progress.Phase = "pulling"
		progress.Progress = 0
		progress.CurrentBytes, progress.TotalBytes = 0, 0
		progress.SpeedBytesPerSecond, progress.ETASeconds = 0, 0
		progress.Estimated = false
		progress.Message = "运行镜像已导入算力舱，准备模型服务"
		progress.TotalFiles, progress.CompletedFiles = 1, 1
		progress.CurrentFile, progress.CurrentFileIndex = image.Name, 1
		progress.Files = []ArtifactFileProgress{{Role: "runtime-image", Name: image.Name, Status: "completed", DownloadedBytes: image.Size, TotalBytes: image.Size, Progress: 100}}
	case !progress.ImageLoaded && (phase == "completed" || phase == "succeeded"):
		progress.Phase = "transferring"
		progress.Progress = 0
		progress.CurrentBytes, progress.TotalBytes = 0, image.Size
		progress.SpeedBytesPerSecond, progress.ETASeconds = 0, 0
		progress.Estimated = false
		progress.Message = "制品已下载并校验，准备传输到算力舱"
		progress.TotalFiles, progress.CompletedFiles = 1, 0
		progress.CurrentFile, progress.CurrentFileIndex = image.Name, 1
		progress.Files = []ArtifactFileProgress{{Role: "runtime-image", Name: image.Name, Status: "transferring", TotalBytes: image.Size}}
	}
	return progress
}

func phaseProgressPercent(progress ArtifactProgress) int {
	value := clampPercent(progress.Progress)
	phase := strings.ToLower(strings.TrimSpace(progress.Phase))
	if !progress.Estimated && progress.TotalBytes > 0 && progress.CurrentBytes >= 0 &&
		(phase == "downloading" || phase == "verifying" || phase == "transferring" || phase == "") {
		value = clampPercent(int(progress.CurrentBytes * 100 / progress.TotalBytes))
	}
	return value
}

func progressRange(start, span, local int) int {
	if span <= 0 {
		return clampPercent(start)
	}
	return clampPercent(start + clampPercent(local)*span/100)
}

func deploymentProgressStageMessage(progress ArtifactProgress) (string, string) {
	phase := strings.ToLower(strings.TrimSpace(progress.Phase))
	if phase == "" {
		phase = "downloading"
	}
	switch phase {
	case "checking":
		return "checking", "检查网盘中的模型制品与运行镜像"
	case "queued":
		return "queued", "等待下载模型制品到网盘"
	case "downloading":
		return "downloading", "下载模型分片与运行镜像到网盘"
	case "verifying":
		return "verifying", "校验网盘制品 SHA256"
	case "transferring":
		return "transferring", "网盘 → 四台算力舱：传输模型与镜像"
	case "loading":
		return "loading", "算力舱正在导入 Docker 镜像"
	case "completed", "succeeded":
		if progress.ImageLoaded {
			message := strings.TrimSpace(progress.Message)
			if message == "" {
				message = "运行镜像已导入算力舱"
			}
			return "loading", message
		}
		return "transferring", "网盘 → 四台算力舱：准备传输"
	case "downloaded":
		return "transferring", "网盘制品已校验，准备传输到算力舱"
	case "failed":
		return "failed", "制品处理失败"
	case "canceled":
		return "canceled", "制品处理已中止"
	default:
		return phase, progress.Message
	}
}

func deploymentServiceStageMessage(status HostServiceDeployStatus) (string, string, int, int) {
	message := strings.TrimSpace(status.Message)
	if message == "" {
		message = "启动AI模型"
	}
	lower := strings.ToLower(message + " " + status.Stage + " " + status.CurrentLayer)
	phase := "starting"
	base, span := progressServiceStart, progressServiceStartSpan
	switch {
	case status.Stage == "downloading_model":
		phase, base, span = "downloading_model", progressModelStart, progressModelSpan
	case status.Stage == "verifying_model":
		phase, base, span = "verifying_model", progressModelVerifyStart, progressModelVerifySpan
	case status.Stage == "loading_weights" || strings.Contains(lower, "weight") || strings.Contains(lower, "权重"):
		phase, base, span = "loading_weights", progressWeightsStart, progressWeightsSpan
	case status.Stage == "initializing_kv" || strings.Contains(lower, "kv") || strings.Contains(lower, "cache") || strings.Contains(lower, "初始化"):
		phase, base, span = "initializing_kv", progressKVStart, progressKVSpan
	case status.Stage == "compiling_kernels" || strings.Contains(lower, "compile") || strings.Contains(lower, "graph") || strings.Contains(lower, "cuda") || strings.Contains(lower, "编译"):
		phase, base, span = "compiling_kernels", progressKernelStart, progressKernelSpan
	case status.Stage == "health_check" || status.Stage == "waiting" || strings.Contains(lower, "health") || strings.Contains(lower, "wait") || strings.Contains(lower, "健康"):
		phase, base, span = "health_check", progressHealthStart, progressHealthSpan
	case status.Stage == "pulling" || status.Stage == "prepare" || strings.Contains(lower, "pull") || strings.Contains(lower, "image"):
		phase, base, span = "pulling", progressServicePullStart, progressServicePullSpan
	case status.Stage == "completed" || status.Status == "complete":
		phase, base, span = "health_check", progressHealthStart, progressHealthSpan
	}
	switch phase {
	case "starting":
		if status.AggregateProgress || strings.Contains(lower, "start") {
			message = "启动AI模型与多模态编码器"
		}
	case "loading_weights":
		message = "加载四机 TP=4 模型权重与 Engram 分片"
	case "initializing_kv":
		message = "初始化 KV Cache 与 TMR 零拷贝环网"
	case "compiling_kernels":
		message = "捕获 CUDA Graph"
	case "health_check":
		if status.Stage == "completed" || status.Status == "complete" {
			message = "模型服务已启动，确认 API 与多模态健康状态"
		} else {
			message = "等待模型服务健康检查"
		}
	}
	p := clampPercent(status.Progress)
	if status.Total > 0 && status.Current >= 0 && phase != "pulling" {
		p = clampPercent(int(status.Current * 100 / status.Total))
	}
	if status.AggregateProgress {
		progress := clampPercent(status.Progress)
		if progress >= 100 {
			progress = 99
		}
		if status.PhaseProgress > 0 {
			p = clampPercent(status.PhaseProgress)
		} else {
			p = aggregatePhaseProgress(phase, progress)
		}
		return phase, message, progress, p
	}
	progress := progressRange(base, span, p)
	if progress >= 100 {
		progress = 99
	}
	return phase, message, progress, p
}

func aggregatePhaseProgress(phase string, progress int) int {
	base, span := progressServiceStart, progressServiceStartSpan
	switch phase {
	case "downloading_model":
		base, span = progressModelStart, progressModelSpan
	case "verifying_model":
		base, span = progressModelVerifyStart, progressModelVerifySpan
	case "loading_weights":
		base, span = progressWeightsStart, progressWeightsSpan
	case "initializing_kv":
		base, span = progressKVStart, progressKVSpan
	case "compiling_kernels":
		base, span = progressKernelStart, progressKernelSpan
	case "health_check", "waiting":
		base, span = progressHealthStart, progressHealthSpan
	case "pulling", "prepare":
		base, span = progressServicePullStart, progressServicePullSpan
	case "starting", "deploying":
		base, span = progressServiceStart, progressServiceStartSpan
	}
	if progress <= base || span <= 0 {
		return 0
	}
	if progress >= base+span {
		return 100
	}
	return clampPercent((progress - base) * 100 / span)
}

func (s *Server) deployServiceWithProgress(ctx context.Context, serialNumber, userID string, request DeployServiceRequest, onProgress func(HostServiceDeployStatus)) error {
	done := make(chan error, 1)
	go func() {
		done <- s.postHostJSONWithClient(ctx, s.deploymentClient, "/devices/"+url.PathEscape(serialNumber)+"/services/deploy", request, userID, nil)
	}()
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	started := time.Now()
	for {
		select {
		case err := <-done:
			if ctx.Err() == nil {
				s.emitServiceDeployProgress(ctx, serialNumber, userID, request.ServiceID, time.Since(started), true, onProgress)
			}
			return err
		case <-ticker.C:
			if s.emitServiceDeployProgress(ctx, serialNumber, userID, request.ServiceID, time.Since(started), false, onProgress) {
				continue
			}
			if onProgress != nil {
				phase, message, progress, phaseProgress := estimatedServiceProgress(time.Since(started))
				onProgress(HostServiceDeployStatus{Stage: phase, Status: "estimated", Progress: progress, PhaseProgress: phaseProgress, AggregateProgress: true, Estimated: true, Message: message})
			}
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

func (s *Server) emitServiceDeployProgress(ctx context.Context, serialNumber, userID, serviceID string, elapsed time.Duration, allowTerminal bool, onProgress func(HostServiceDeployStatus)) bool {
	status, err := s.fetchServiceDeployProgress(ctx, serialNumber, userID, serviceID)
	if err != nil {
		return false
	}
	if !allowTerminal && serviceDeployStatusTerminal(status) {
		return false
	}
	if onProgress == nil {
		return true
	}
	if estimate, ok := coarseServiceProgressEstimate(status, elapsed); ok {
		onProgress(estimate)
	} else {
		onProgress(status)
	}
	return true
}

func serviceDeployStatusTerminal(status HostServiceDeployStatus) bool {
	stage := strings.ToLower(strings.TrimSpace(status.Stage))
	state := strings.ToLower(strings.TrimSpace(status.Status))
	return stage == "completed" || stage == "failed" || stage == "canceled" ||
		state == "complete" || state == "failed" || state == "canceled" || state == "error"
}

func coarseServiceProgressEstimate(status HostServiceDeployStatus, elapsed time.Duration) (HostServiceDeployStatus, bool) {
	if status.AggregateProgress && !status.Estimated && status.Status != "estimated" {
		return status, false
	}
	if status.Stage == "pulling" && (status.Total > 0 || status.Current > 0) {
		return status, false
	}
	lower := strings.ToLower(strings.TrimSpace(status.Message + " " + status.CurrentLayer))
	if phase := explicitServiceStartupPhase(status.Stage, lower); phase != "" {
		if !status.Estimated && status.Status != "estimated" && status.PhaseProgress > 10 {
			return status, false
		}
		return estimatedExplicitServiceProgress(status, phase, elapsed), true
	}
	switch status.Stage {
	case "starting", "waiting":
		phase, message, progress, phaseProgress := estimatedServiceProgress(elapsed)
		return HostServiceDeployStatus{ServiceID: status.ServiceID, Stage: phase, Status: "estimated", Progress: progress, PhaseProgress: phaseProgress, AggregateProgress: true, Estimated: true, Message: message}, true
	default:
		return status, false
	}
}

func explicitServiceStartupPhase(stage, lower string) string {
	switch strings.ToLower(strings.TrimSpace(stage)) {
	case "downloading_model", "verifying_model", "loading_weights", "initializing_kv", "compiling_kernels", "health_check":
		return strings.ToLower(strings.TrimSpace(stage))
	}
	switch {
	case strings.Contains(lower, "weight") || strings.Contains(lower, "dsw") || strings.Contains(lower, "safetensor"):
		return "loading_weights"
	case strings.Contains(lower, "kv") || strings.Contains(lower, "cache") || strings.Contains(lower, "ring"):
		return "initializing_kv"
	case strings.Contains(lower, "compile") || strings.Contains(lower, "graph") || strings.Contains(lower, "cuda"):
		return "compiling_kernels"
	default:
		return ""
	}
}

func estimatedExplicitServiceProgress(status HostServiceDeployStatus, phase string, elapsed time.Duration) HostServiceDeployStatus {
	base, span, expected, message := progressServiceStart, progressServiceStartSpan, 30*time.Second, "启动AI模型"
	switch phase {
	case "loading_weights":
		base, span, expected, message = progressWeightsStart, progressWeightsSpan, 120*time.Second, "加载四机 TP=4 模型权重"
	case "initializing_kv":
		base, span, expected, message = progressKVStart, progressKVSpan, 90*time.Second, "初始化 KV Cache 与 TMR 环网"
	case "compiling_kernels":
		base, span, expected, message = progressKernelStart, progressKernelSpan, 60*time.Second, "捕获 CUDA Graph"
	case "health_check":
		base, span, expected, message = progressHealthStart, progressHealthSpan, 120*time.Second, "等待模型服务健康检查"
	}
	floor := clampPercent(status.PhaseProgress)
	if floor == 0 {
		floor = 1
	}
	elapsedFraction := elapsed.Seconds() / expected.Seconds()
	if elapsedFraction < 0 {
		elapsedFraction = 0
	}
	if elapsedFraction > 1 {
		elapsedFraction = 1
	}
	phaseProgress := floor + int(elapsedFraction*float64(95-floor))
	if phaseProgress > 95 {
		phaseProgress = 95
	}
	status.Stage = phase
	status.Status = "estimated"
	status.Progress = progressRange(base, span, phaseProgress)
	if status.Progress >= 100 {
		status.Progress = 99
	}
	status.PhaseProgress = phaseProgress
	status.AggregateProgress = true
	status.Estimated = true
	status.Message = message
	return status
}

func estimatedServiceProgress(elapsed time.Duration) (string, string, int, int) {
	seconds := elapsed.Seconds()
	switch {
	case seconds < 20:
		p := int(seconds / 20 * 100)
		return "starting", "启动AI模型与多模态编码器", progressRange(progressServiceStart, progressServiceStartSpan, p), p
	case seconds < 120:
		p := int((seconds - 20) / 100 * 100)
		return "loading_weights", "加载四机 TP=4 模型权重", progressRange(progressWeightsStart, progressWeightsSpan, p), p
	case seconds < 180:
		p := int((seconds - 120) / 60 * 100)
		return "initializing_kv", "初始化 KV Cache 与 TMR 环网", progressRange(progressKVStart, progressKVSpan, p), p
	case seconds < 240:
		p := int((seconds - 180) / 60 * 100)
		return "compiling_kernels", "捕获 CUDA Graph", progressRange(progressKernelStart, progressKernelSpan, p), p
	default:
		return "health_check", "等待模型服务健康检查", progressRange(progressHealthStart, progressHealthSpan, 50), 50
	}
}

func artifactProgressFromResponse(response ArtifactPrepareResponse) ArtifactProgress {
	return ArtifactProgress{
		TotalFiles:          response.TotalFiles,
		CompletedFiles:      response.CompletedFiles,
		CurrentFile:         response.CurrentFile,
		CurrentFileIndex:    response.CurrentFileIndex,
		Progress:            response.Progress,
		Phase:               response.Phase,
		CurrentBytes:        response.CurrentBytes,
		TotalBytes:          response.TotalBytes,
		SpeedBytesPerSecond: response.SpeedBytesPerSecond,
		ETASeconds:          response.ETASeconds,
		Estimated:           response.Estimated,
		Message:             response.Message,
		Files:               append([]ArtifactFileProgress(nil), response.Files...),
	}
}

func (s *Server) requestArtifactPreparation(ctx context.Context, userID string, request ArtifactPrepareRequest) (ArtifactPrepareResponse, error) {
	resp, err := s.doJSON(ctx, http.MethodPost, s.hostPath("/artifacts/prepare"), request, userID)
	if err != nil {
		return ArtifactPrepareResponse{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted && resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return ArtifactPrepareResponse{}, fmt.Errorf("artifact preparation host returned %s: %s", resp.Status, strings.TrimSpace(string(body)))
	}
	var response ArtifactPrepareResponse
	if err := json.NewDecoder(resp.Body).Decode(&response); err != nil {
		return ArtifactPrepareResponse{}, err
	}
	return response, nil
}

var errArtifactPreparationMissing = errors.New("主项目下载任务已失效")

func (s *Server) fetchArtifactPreparationResuming(ctx context.Context, userID, jobID string, request ArtifactPrepareRequest) (ArtifactPrepareResponse, error) {
	response, err := s.fetchArtifactPreparation(ctx, userID, jobID)
	if errors.Is(err, errArtifactPreparationMissing) {
		if ctx.Err() != nil {
			return ArtifactPrepareResponse{}, ctx.Err()
		}
		return s.requestArtifactPreparation(ctx, userID, request)
	}
	return response, err
}

func (s *Server) fetchArtifactPreparation(ctx context.Context, userID, jobID string) (ArtifactPrepareResponse, error) {
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/artifacts/prepare/"+url.PathEscape(jobID)), nil, userID)
	if err != nil {
		return ArtifactPrepareResponse{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return ArtifactPrepareResponse{}, errArtifactPreparationMissing
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return ArtifactPrepareResponse{}, fmt.Errorf("artifact preparation status host returned %s: %s", resp.Status, strings.TrimSpace(string(body)))
	}
	var response ArtifactPrepareResponse
	if err := json.NewDecoder(resp.Body).Decode(&response); err != nil {
		return ArtifactPrepareResponse{}, err
	}
	return response, nil
}

func (s *Server) postArtifactPreparationCancel(ctx context.Context, userID, jobID string) (ArtifactPrepareResponse, error) {
	resp, err := s.doJSON(ctx, http.MethodPost, s.hostPath("/artifacts/prepare/"+url.PathEscape(jobID)+"/cancel"), nil, userID)
	if err != nil {
		return ArtifactPrepareResponse{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return ArtifactPrepareResponse{}, fmt.Errorf("artifact preparation cancel host returned %s: %s", resp.Status, strings.TrimSpace(string(body)))
	}
	var response ArtifactPrepareResponse
	if err := json.NewDecoder(resp.Body).Decode(&response); err != nil {
		return ArtifactPrepareResponse{}, err
	}
	return response, nil
}

func (s *Server) fetchImageLoad(ctx context.Context, serialNumber, userID, jobID string) (ImageLoadResponse, error) {
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serialNumber)+"/images/load/"+url.PathEscape(jobID)), nil, userID)
	if err != nil {
		return ImageLoadResponse{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return ImageLoadResponse{}, fmt.Errorf("image load status host returned %s: %s", resp.Status, strings.TrimSpace(string(body)))
	}
	var response ImageLoadResponse
	if err := json.NewDecoder(resp.Body).Decode(&response); err != nil {
		return ImageLoadResponse{}, err
	}
	return response, nil
}

func (s *Server) fetchServiceDeployProgress(ctx context.Context, serialNumber, userID, serviceID string) (HostServiceDeployStatus, error) {
	path := "/devices/" + url.PathEscape(serialNumber) + "/services/progress?serviceId=" + url.QueryEscape(serviceID)
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath(path), nil, userID)
	if err != nil {
		return HostServiceDeployStatus{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return HostServiceDeployStatus{}, fmt.Errorf("service deployment progress host returned %s: %s", resp.Status, strings.TrimSpace(string(body)))
	}
	var status HostServiceDeployStatus
	if err := json.NewDecoder(resp.Body).Decode(&status); err != nil {
		return HostServiceDeployStatus{}, err
	}
	return status, nil
}

func (s *Server) serviceStartFailureDetail(serialNumber, userID, serviceID string, started time.Time, fallback error) string {
	message := "模型服务启动失败"
	if fallback != nil && strings.TrimSpace(fallback.Error()) != "" {
		message = fallback.Error()
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if status, err := s.fetchServiceDeployProgress(ctx, serialNumber, userID, serviceID); err == nil && strings.TrimSpace(status.Error) != "" && serviceProgressBelongsToDeployment(status, started) {
		message = status.Error
	}
	return normalizeHostErrorMessage(message)
}

func serviceProgressBelongsToDeployment(status HostServiceDeployStatus, started time.Time) bool {
	if !serviceDeployStatusTerminal(status) || status.FinishedAt <= 0 || status.StartedAt <= 0 || started.IsZero() {
		return false
	}
	startedUnix := started.Unix()
	return status.StartedAt >= startedUnix-30 && status.FinishedAt >= startedUnix-30
}

func (s *Server) postImageLoadCancel(ctx context.Context, serialNumber, userID, jobID string) (ImageLoadResponse, error) {
	resp, err := s.doJSON(ctx, http.MethodPost, s.hostPath("/devices/"+url.PathEscape(serialNumber)+"/images/load/"+url.PathEscape(jobID)+"/cancel"), nil, userID)
	if err != nil {
		return ImageLoadResponse{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return ImageLoadResponse{}, fmt.Errorf("image load cancel host returned %s: %s", resp.Status, strings.TrimSpace(string(body)))
	}
	var response ImageLoadResponse
	if err := json.NewDecoder(resp.Body).Decode(&response); err != nil {
		return ImageLoadResponse{}, err
	}
	return response, nil
}

func (s *Server) fetchDevices(ctx context.Context, userID string) ([]Device, error) {
	var hosts []HostDevice
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices"), nil, userID)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("device host returned %s", resp.Status)
	}
	if err := json.NewDecoder(resp.Body).Decode(&hosts); err != nil {
		return nil, fmt.Errorf("decode devices: %w", err)
	}
	items := make([]Device, 0, len(hosts))
	for _, host := range hosts {
		if !isSupportedDevice(host.Model, host.TwModel) {
			continue
		}
		items = append(items, Device{
			SerialNumber: host.SerialNumber,
			Name:         host.Name,
			Model:        host.Model,
			TwModel:      host.TwModel,
			IP:           host.IP,
			Port:         glmAPIPort,
			AgentPort:    host.AgentPort,
			Online:       host.Online,
			LastError:    host.LastError,
		})
	}
	return items, nil
}

func isSupportedDevice(model, twModel string) bool {
	modelText := strings.ToLower(strings.TrimSpace(model))
	twModelText := strings.ToLower(strings.TrimSpace(twModel))
	if twModelText != "" {
		return strings.Contains(twModelText, "t5000")
	}
	return strings.Contains(modelText, "thor") || strings.Contains(modelText, "t5000")
}

func (s *Server) fetchProcessStatus(ctx context.Context, serialNumber, userID string) (HostProcessStatus, error) {
	var status HostProcessStatus
	resp, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serialNumber)+"/process/status"), nil, userID)
	if err != nil {
		return status, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return status, fmt.Errorf("process status host returned %s", resp.Status)
	}
	if err := json.NewDecoder(resp.Body).Decode(&status); err != nil {
		return status, err
	}
	return status, nil
}

func processRequiresStop(status HostProcessStatus) (bool, []string) {
	reasons := make([]string, 0)
	if len(status.OllamaPs) > 0 {
		reasons = append(reasons, "检测到正在运行的 Ollama 模型")
	}
	for serviceID, service := range status.Services {
		if isConflictingService(serviceID, service) {
			if serviceID == config.DefaultServiceName || serviceID == config.WorkerServiceName {
				reasons = append(reasons, "检测到模型服务 "+config.PublicServiceName)
			} else {
				reasons = append(reasons, "检测到其他模型服务")
			}
		}
	}
	return len(reasons) > 0, reasons
}

func conflictingProcessIDs(status HostProcessStatus) []string {
	seen := make(map[string]struct{})
	packageIDs := make([]string, 0, len(status.OllamaPs)+len(status.Services))
	add := func(packageID string) {
		packageID = strings.TrimSpace(packageID)
		if packageID == "" {
			return
		}
		if _, exists := seen[packageID]; exists {
			return
		}
		seen[packageID] = struct{}{}
		packageIDs = append(packageIDs, packageID)
	}
	for _, process := range status.OllamaPs {
		add(process.PackageID)
	}
	for serviceID, service := range status.Services {
		if isConflictingService(serviceID, service) {
			add(serviceID)
		}
	}
	sort.Strings(packageIDs)
	return packageIDs
}

func isConflictingService(serviceID string, service HostServiceStatus) bool {
	if serviceID == config.DefaultServiceName || serviceID == config.WorkerServiceName {
		return true
	}
	name := strings.ToLower(serviceID)
	return service.MemoryUsage >= 1<<30 ||
		strings.Contains(name, "vllm") ||
		strings.Contains(name, "glm") ||
		strings.Contains(name, "qwen") ||
		strings.Contains(name, "llama") ||
		strings.Contains(name, "model") ||
		strings.Contains(name, "deepseek") ||
		strings.Contains(name, "deepinfer") ||
		strings.Contains(name, "tensorfold") ||
		strings.Contains(name, "ollama")
}

func publicServiceText(message string) string {
	message = strings.ReplaceAll(message, "/lzcapp/run/mnt/home", "网盘")
	message = strings.ReplaceAll(message, "/lzcapp/document", "网盘")
	message = strings.ReplaceAll(message, config.WorkerServiceName, config.PublicServiceName)
	message = strings.ReplaceAll(message, config.DefaultServiceName, config.PublicServiceName)
	message = strings.ReplaceAll(message, config.RuntimeImage, config.PublicServiceName)
	return strings.ReplaceAll(message, config.DefaultModelName, config.PublicServiceName)
}

func isHealthBodyReady(body string) bool {
	trimmed := strings.TrimSpace(body)
	if trimmed == "ok" {
		return true
	}
	var payload struct {
		Ready bool   `json:"ready"`
		OK    bool   `json:"ok"`
		Status string `json:"status"`
	}
	if json.Unmarshal([]byte(trimmed), &payload) == nil {
		return payload.Ready || payload.OK || strings.EqualFold(payload.Status, "ok") || strings.EqualFold(payload.Status, "ready")
	}
	return false
}

func (s *Server) waitHealthyWithProgress(ctx context.Context, serialNumber, userID string, contextLength int, onProgress func(time.Duration)) error {
	started := time.Now()
	for {
		var result HealthResponse
		err := s.postHostJSON(ctx, "/devices/"+url.PathEscape(serialNumber)+"/services/health", HealthRequest{Port: glmAPIPort, Path: "/v1/models"}, userID, &result)
		if err == nil && result.Healthy {
			var payload struct {
				Data []struct {
					ID          string `json:"id"`
					MaxModelLen *int   `json:"max_model_len"`
				} `json:"data"`
			}
			if json.Unmarshal([]byte(result.Body), &payload) == nil {
				for _, model := range payload.Data {
					if model.ID != config.PublicModelID || model.MaxModelLen == nil || *model.MaxModelLen != contextLength {
						continue
					}
					var health HealthResponse
					err = s.postHostJSON(ctx, "/devices/"+url.PathEscape(serialNumber)+"/services/health", HealthRequest{Port: glmAPIPort, Path: "/health"}, userID, &health)
					if err == nil && health.Healthy && isHealthBodyReady(health.Body) {
						return nil
					}
				}
			}
		}
		if onProgress != nil {
			onProgress(time.Since(started))
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(2 * time.Second):
		}
	}
}

func (s *Server) hostPath(path string) string { return s.backendURL + "/model-host/v1" + path }

func (s *Server) postHostJSON(ctx context.Context, path string, body any, userID string, result any) error {
	return s.postHostJSONWithClient(ctx, s.client, path, body, userID, result)
}

func (s *Server) postHostJSONWithClient(ctx context.Context, client *http.Client, path string, body any, userID string, result any) error {
	resp, err := s.doJSONWithClient(ctx, client, http.MethodPost, s.hostPath(path), body, userID)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return hostResponseError(resp.Status, data)
	}
	if result != nil {
		return json.NewDecoder(resp.Body).Decode(result)
	}
	return nil
}

func hostResponseError(status string, data []byte) error {
	message := strings.TrimSpace(string(data))
	var payload struct {
		Detail string `json:"detail"`
		Error  string `json:"error"`
		Err    string `json:"err"`
	}
	if len(data) > 0 && json.Unmarshal(data, &payload) == nil {
		switch {
		case strings.TrimSpace(payload.Detail) != "":
			message = payload.Detail
		case strings.TrimSpace(payload.Error) != "":
			message = payload.Error
		case strings.TrimSpace(payload.Err) != "":
			message = payload.Err
		}
	}
	message = normalizeHostErrorMessage(message)
	if message == "" {
		message = "主程序返回 " + status
	}
	return errors.New(message)
}

func normalizeHostErrorMessage(message string) string {
	message = strings.TrimSpace(message)
	const externalPrefix = "external service start failed:"
	if strings.HasPrefix(strings.ToLower(message), externalPrefix) {
		message = strings.TrimSpace(message[len(externalPrefix):])
		if separator := strings.Index(message, ": "); separator >= 0 {
			message = strings.TrimSpace(message[separator+2:])
		}
	}
	return publicServiceText(message)
}

func (s *Server) doJSON(ctx context.Context, method, rawURL string, body any, userID string) (*http.Response, error) {
	return s.doJSONWithClient(ctx, s.client, method, rawURL, body, userID)
}

func (s *Server) doJSONWithClient(ctx context.Context, client *http.Client, method, rawURL string, body any, userID string) (*http.Response, error) {
	var reader io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		reader = bytes.NewReader(data)
	}
	return s.newRequestWithClient(ctx, client, method, rawURL, reader, "application/json", userID)
}

func (s *Server) newRequestWithClient(ctx context.Context, client *http.Client, method, rawURL string, body io.Reader, contentType, userID string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, rawURL, body)
	if err != nil {
		return nil, err
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	if strings.TrimSpace(userID) != "" {
		req.Header.Set("X-HC-User-ID", strings.TrimSpace(userID))
	}
	if client == nil {
		client = s.client
	}
	return client.Do(req)
}

func (s *Server) findDevice(serial, userID string) (Device, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.deviceBySerialLocked(serial, userID)
}

func (s *Server) deviceBySerialLocked(serial, userID string) (Device, bool) {
	for _, device := range s.devices[userID] {
		if device.SerialNumber == serial {
			return device, true
		}
	}
	return Device{}, false
}

func (s *Server) updateAccessibilityLocked(userID string, devices []Device) {
	statusBySerial := make(map[string]bool, len(devices))
	for _, device := range devices {
		statusBySerial[device.SerialNumber] = device.Online
	}
	for _, record := range s.records {
		if record.UserID != userID || (record.Status != "succeeded" && record.Status != "stopped") {
			continue
		}
		online := len(record.SerialNumbers) == dsvRequiredDevices
		for _, serialNumber := range record.SerialNumbers {
			current, ok := statusBySerial[serialNumber]
			online = online && ok && current
		}
		record.Accessible = online
	}
}

func (s *Server) updateRecord(id string, update func(*DeploymentRecord)) bool {
	s.mu.Lock()
	updated := false
	if record, ok := s.records[id]; ok {
		if record.Status != "canceled" && record.Status != "failed" && record.Status != "succeeded" {
			previousProgress := clampPercent(record.Progress)
			previousStage := record.Stage
			previousMessage := record.Message
			previousPhaseProgress := record.PhaseProgress
			previousCurrentBytes := record.CurrentBytes
			previousTotalBytes := record.TotalBytes
			before := deploymentLogKey(record)
			update(record)
			record.Progress = clampPercent(record.Progress)
			if record.Status != "canceled" && record.Status != "failed" && record.Status != "succeeded" &&
				deploymentStageRank(record.Stage) < deploymentStageRank(previousStage) {
				record.Stage = previousStage
				record.Message = previousMessage
				record.PhaseProgress = previousPhaseProgress
			}
			if record.Progress < previousProgress {
				record.Progress = previousProgress
			}
			if record.Stage == previousStage && record.PhaseProgress < previousPhaseProgress {
				record.PhaseProgress = previousPhaseProgress
			}
			if record.Stage == previousStage && record.TotalBytes > 0 && record.TotalBytes == previousTotalBytes && record.CurrentBytes < previousCurrentBytes {
				record.CurrentBytes = previousCurrentBytes
			}
			record.PhaseProgress = clampPercent(record.PhaseProgress)
			if before != deploymentLogKey(record) {
				appendDeploymentLog(record)
			}
			record.ElapsedSeconds = time.Since(record.StartedAt).Seconds()
			_ = s.flushLocked()
			updated = true
		}
	}
	s.mu.Unlock()
	return updated
}

func deploymentLogKey(record *DeploymentRecord) string {
	return strings.Join([]string{record.Status, record.Stage, record.Message, record.Error}, "\x00")
}

func deploymentStageRank(stage string) int {
	if stage == "restoring_cache" || stage == "checking_network" {
		return 8
	}
	if stage == "exporting_cache" {
		return 15
	}
	switch strings.ToLower(strings.TrimSpace(stage)) {
	case "queued":
		return 1
	case "checking":
		return 2
	case "stopping":
		return 3
	case "downloading":
		return 4
	case "verifying":
		return 5
	case "transferring":
		return 6
	case "loading":
		return 7
	case "deploying", "prepare":
		return 8
	case "pulling":
		return 9
	case "starting":
		return 10
	case "downloading_model", "verifying_model":
		return 11
	case "loading_weights":
		return 12
	case "initializing_kv":
		return 13
	case "compiling_kernels":
		return 14
	case "health_check", "waiting":
		return 15
	case "completed", "ready", "succeeded":
		return 16
	default:
		return 0
	}
}

func cloneDeploymentRecord(record *DeploymentRecord) DeploymentRecord {
	copyRecord := *record
	if record.OpticalNetwork != nil {
		network := *record.OpticalNetwork
		copyRecord.OpticalNetwork = &network
	}
	if record.PreparedCacheKeys != nil {
		copyRecord.PreparedCacheKeys = make(map[string]string, len(record.PreparedCacheKeys))
		for serial, key := range record.PreparedCacheKeys {
			copyRecord.PreparedCacheKeys[serial] = key
		}
	}
	copyRecord.Phase = copyRecord.Stage
	copyRecord.ProtectedProcessIDs = append([]string(nil), record.ProtectedProcessIDs...)
	copyRecord.SerialNumbers = append([]string(nil), record.SerialNumbers...)
	copyRecord.Message = publicServiceText(copyRecord.Message)
	copyRecord.Error = publicServiceText(copyRecord.Error)
	if record.Logs != nil {
		copyRecord.Logs = append([]DeploymentLog(nil), record.Logs...)
		for index := range copyRecord.Logs {
			copyRecord.Logs[index].Message = publicServiceText(copyRecord.Logs[index].Message)
		}
	}
	if record.Files != nil {
		copyRecord.Files = append([]ArtifactFileProgress(nil), record.Files...)
	}
	return copyRecord
}

func appendDeploymentLog(record *DeploymentRecord) {
	message := strings.TrimSpace(record.Message)
	if failure := strings.TrimSpace(record.Error); failure != "" {
		if message != "" {
			message += ": "
		}
		message += failure
	}
	if message == "" {
		message = strings.TrimSpace(record.Stage)
	}
	if message == "" {
		return
	}
	appendDeploymentLogText(record, message)
}

func appendDeploymentLogText(record *DeploymentRecord, message string) {
	message = strings.TrimSpace(publicServiceText(message))
	if message == "" {
		return
	}
	record.Logs = append(record.Logs, DeploymentLog{Timestamp: time.Now().UTC(), Message: message})
	if len(record.Logs) > 2000 {
		record.Logs = append([]DeploymentLog(nil), record.Logs[len(record.Logs)-2000:]...)
	}
}

func (s *Server) finishRecord(id, status, stage, message, failure, apiURL string) {
	s.updateRecord(id, func(record *DeploymentRecord) {
		record.Status, record.Stage, record.Message = status, stage, publicServiceText(message)
		record.Error, record.APIURL = publicServiceText(failure), apiURL
		record.DiskSpaceFailure = status == "failed" && isDiskSpaceFailure(failure)
		record.FinishedAt = time.Now().UTC()
		record.ElapsedSeconds = record.FinishedAt.Sub(record.StartedAt).Seconds()
	})
}

func (s *Server) load() error {
	data, err := os.ReadFile(s.dataPath)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("read deployment records: %w", err)
	}
	var records []persistedDeploymentRecord
	if err := json.Unmarshal(data, &records); err != nil {
		return fmt.Errorf("parse deployment records: %w", err)
	}
	identityUpdated := false
	for index := range records {
		record := records[index].DeploymentRecord
		record.UserID = records[index].UserID
		if isDeploymentActive(record.Status) {
			record.Status = "failed"
			record.Stage = "failed"
			record.Error = "部署程序已重启，请重试部署"
			record.FinishedAt = time.Now().UTC()
			appendDeploymentLog(&record)
			identityUpdated = true
		}
		identityUpdated = refreshDeploymentModelIdentity(&record) || identityUpdated
		s.records[record.ID] = &record
	}
	if identityUpdated {
		return s.flushLocked()
	}
	return nil
}

func (s *Server) flushLocked() error {
	records := make([]persistedDeploymentRecord, 0, len(s.records))
	for _, record := range s.records {
		copyRecord := cloneDeploymentRecord(record)
		copyRecord.StopExisting = false
		records = append(records, persistedDeploymentRecord{DeploymentRecord: copyRecord, UserID: record.UserID})
	}
	sort.Slice(records, func(i, j int) bool { return records[i].StartedAt.Before(records[j].StartedAt) })
	data, err := json.MarshalIndent(records, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.dataPath + ".tmp"
	if err := os.WriteFile(tmp, append(data, '\n'), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.dataPath)
}

func networkDriveRoot(uid string) (string, error) {
	uid = strings.TrimSpace(uid)
	if uid == "" || uid == "." || uid == ".." || filepath.Base(uid) != uid || strings.ContainsAny(uid, "/\\\x00\r\n") {
		return "", errors.New("user id is invalid")
	}
	return filepath.Join("/lzcapp/run/mnt/home", strings.Trim(NetworkDriveDisplay, "/")), nil
}

func RenderCompose(rank, concurrency, contextLength int, modelRoot, provider, mgmtIP, fleetCtrlIPs, driver, hardware string) ([]byte, error) {
	return composeForNode(rank, concurrency, contextLength, modelRoot, provider, mgmtIP, fleetCtrlIPs, driver, hardware)
}

func requestUserID(r *http.Request) string {
	if userID := strings.TrimSpace(r.Header.Get("X-HC-User-ID")); userID != "" {
		return userID
	}
	return strings.TrimSpace(os.Getenv("LAZYCAT_USER_ID"))
}

func randomID() (string, error) {
	var value [12]byte
	if _, err := rand.Read(value[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(value[:]), nil
}

func decodeJSON(r *http.Request, target any) error {
	decoder := json.NewDecoder(io.LimitReader(r.Body, 1<<20))
	decoder.DisallowUnknownFields()
	return decoder.Decode(target)
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func writeError(w http.ResponseWriter, status int, err error) {
	writeJSON(w, status, map[string]string{"error": err.Error()})
}
