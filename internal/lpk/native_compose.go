package lpk

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"net/netip"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"glm53-exlr8-k4-tp4-platform/internal/config"
)

// options: root, provider, mgmtIP, fleetCtrlIPs (4 comma-separated private IPv4s),
// driverSignature, hardwareSignature.
func composeForNode(rank, concurrency, contextLength int, options ...string) ([]byte, error) {
	if rank < 0 || rank >= config.RequiredDeviceCount || concurrency < config.MinConcurrency || concurrency > config.MaxConcurrency {
		return nil, errors.New("invalid node rank or concurrency")
	}
	if contextLength < config.MinContextLength || contextLength > config.MaxContextLength {
		return nil, errors.New("unsupported context length")
	}
	if len(options) < 6 {
		return nil, errors.New("authenticated 4-node TMR optical network preparation is required")
	}
	root := options[0]
	if !filepath.IsAbs(root) || filepath.Clean(root) != root || strings.ContainsAny(root, "\r\n\x00:") {
		return nil, errors.New("invalid model storage root")
	}
	if _, err := normalizeModelProvider(options[1]); err != nil {
		return nil, err
	}
	mgmtAddr, err := netip.ParseAddr(strings.TrimSpace(options[2]))
	if err != nil || !mgmtAddr.Is4() || mgmtAddr.IsLoopback() || mgmtAddr.IsUnspecified() || mgmtAddr.IsMulticast() {
		return nil, errors.New("invalid verified management IPv4 address")
	}
	ctrlParts := strings.Split(options[3], ",")
	if len(ctrlParts) != config.RequiredDeviceCount {
		return nil, errors.New("exactly four verified optical control IPv4 addresses are required")
	}
	seen := map[string]bool{}
	for _, raw := range ctrlParts {
		addr, addrErr := netip.ParseAddr(strings.TrimSpace(raw))
		if addrErr != nil || !addr.Is4() || !addr.IsPrivate() || addr.IsLoopback() || addr.IsUnspecified() || seen[addr.String()] {
			return nil, errors.New("invalid or duplicate optical control IPv4 address")
		}
		seen[addr.String()] = true
	}
	for _, identity := range options[4:6] {
		if !validSHA256(identity) {
			return nil, errors.New("verified hardware and driver identities required")
		}
	}

	env := map[string]string{
		"RANK":                  strconv.Itoa(rank),
		"CONTEXT":               strconv.Itoa(contextLength),
		"CONCURRENCY":           strconv.Itoa(concurrency),
		"PORT":                  strconv.Itoa(glmAPIPort),
		"AIPOD_METRICS_PORT":    strconv.Itoa(glmAPIPort),
		"S2_PORT":               strconv.Itoa(glmS2Port),
		"FABRIC_PORT":           strconv.Itoa(glmFabricPort),
		"SERVED_NAME":           config.PublicModelID,
		"FLEET_CTRL_IPS":        strings.Join(ctrlParts, ","),
		"DRIVER_SIGNATURE":      options[4],
		"HARDWARE_SIGNATURE":    options[5],
		"OPTICAL_HELPER_SHA256": fmt.Sprintf("%x", sha256.Sum256(networkHelper)),
		"CUDA_CACHE_PATH":       "/runtime-cache/nv/ComputeCache",
		"HF_HUB_OFFLINE":        "1",
		"TRANSFORMERS_OFFLINE":  "1",
	}
	if rank == 0 {
		env["MGMT_IP"] = mgmtAddr.String()
	}

	keys := make([]string, 0, len(env))
	for key := range env {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	var values strings.Builder
	for _, key := range keys {
		fmt.Fprintf(&values, "      %s: %s\n", key, strconv.Quote(env[key]))
	}

	health := ""
	if rank == 0 {
		health = `
    healthcheck:
      test: [CMD, python3, /opt/glm-53-exlr8-k4-tp4/healthcheck.py]
      interval: 30s
      timeout: 10s
      retries: 6
      start_period: 12m`
	}

	compose := fmt.Sprintf(`services:
  glm53:
    image: %s
    pull_policy: never
    entrypoint: [python3, /opt/glm-53-exlr8-k4-tp4/run.py]
    restart: unless-stopped
    stop_grace_period: 45s
    network_mode: host
    ipc: host
    gpus: all
    security_opt: [seccomp=unconfined]
    cap_add: [IPC_LOCK, NET_RAW, SYS_ADMIN]
    devices:
      - "/dev/mgbe_zc:/dev/mgbe_zc"
    ulimits:
      memlock: -1
      stack: 67108864%s
    volumes:
      - "/opt/tmr:/opt/tmr:ro"
      - %s
      - %s
      - %s
      - ${LZC_AGENT_CACHE_DIR}/cache:/runtime-cache/cache
      - ${LZC_AGENT_CACHE_DIR}/nv:/runtime-cache/nv
    environment:
%s`, config.RuntimeImage, health,
		strconv.Quote(root+"/common:/common:ro"),
		strconv.Quote(root+"/dflash2:/dflash2:ro"),
		strconv.Quote(fmt.Sprintf("%s/rank%d:/rank:ro", root, rank)),
		values.String(),
	)

	identity := runtimeImageDescriptor().ImageID
	fingerprint := fmt.Sprintf("%x", sha256.Sum256(append([]byte("thor-sm110a-glm53-exlr8-k4-tmr-tp4-v1\n"+identity+"\n"+compose), modelManifestJSON...)))
	compose = strings.ReplaceAll(compose, "${LZC_AGENT_CACHE_DIR}/", "${LZC_AGENT_CACHE_DIR}/cold-"+fingerprint+"/")
	return []byte(compose), nil
}
