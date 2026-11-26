package lpk

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
)

type deviceDiskShortage struct {
	SerialNumber   string
	RequiredBytes  int64
	AvailableBytes int64
}

type diskProfile struct {
	settings deploymentSettings
	rank     int
	master   string
}

func (s *Server) hasPreparedCache(uid, serial, key string) bool {
	if !validSHA256(key) {
		return false
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, record := range s.records {
		if record.UserID == uid && (record.Status == "succeeded" || record.Status == "stopped") &&
			record.PreparedCacheKeys[serial] == key {
			return true
		}
	}
	return false
}

func isDiskSpaceFailure(message string) bool {
	text := strings.ToLower(message)
	for _, part := range []string{"no space left on device", "enospc", "disk quota exceeded", "not enough space", "insufficient disk", "磁盘空间不足", "磁盘已满"} {
		if strings.Contains(text, part) {
			return true
		}
	}
	return false
}

func missingModelBytes(status ArtifactStatus, ranks ...int) (int64, error) {
	if status.Ready {
		return 0, nil
	}
	artifacts, total, err := modelArtifacts(dsvDefaultModelProvider, ranks...)
	if err != nil {
		return 0, err
	}
	if len(status.Missing) == 0 {
		return total, nil
	}
	missing := map[string]bool{}
	for _, name := range status.Missing {
		missing[name] = true
	}
	var size int64
	for role, files := range artifacts {
		for _, file := range files {
			key := role + "/" + file.Name
			if missing[key] {
				size += file.Size
				delete(missing, key)
			}
		}
	}
	if len(missing) > 0 && len(ranks) == 0 {
		return 0, errors.New("主项目返回了未知的模型缺失文件")
	}
	return size, nil
}

func (s *Server) inspectDisk(ctx context.Context, uid string, device Device, resources HostDeviceResources, profiles ...diskProfile) (*deviceDiskShortage, error) {
	if !resources.DiskAvailableKnown {
		return nil, nil
	}
	image := runtimeImageDescriptor()
	ready, err := s.preflightRuntimeImage(ctx, device.SerialNumber, uid, image)
	if err != nil {
		return nil, err
	}
	// Retain 20 GiB for the 16 GiB KV spill directory (/runtime-cache/spill)
	// plus runtime headroom.
	required := int64(20 << 30)
	if !ready {
		unpacked := image.UnpackedSize
		if unpacked <= 0 {
			unpacked = 4 << 30
		}
		required += image.Size + 2*unpacked
	}
	ranks := []int{}
	if len(profiles) > 0 {
		ranks = append(ranks, profiles[0].rank)
	}
	models, err := s.fetchDeviceModelStatus(ctx, device.SerialNumber, uid, dsvDefaultModelProvider, false, ranks...)
	if err != nil {
		return nil, err
	}
	modelSize, err := missingModelBytes(models, ranks...)
	if len(ranks) == 0 && err == nil {
		// A single-device requirements query has no cluster rank yet. Budget
		// the largest single-rank requirement (rank 0 includes vision/), never
		// all four mutually exclusive rank shards at once.
		var maxRankSize int64
		for r := 0; r < dsvRequiredDevices; r++ {
			rankBytes, rankErr := missingModelBytes(models, r)
			if rankErr != nil {
				return nil, rankErr
			}
			if rankBytes > maxRankSize {
				maxRankSize = rankBytes
			}
		}
		modelSize = maxRankSize
	}
	if err != nil {
		return nil, err
	}
	required += modelSize
	if resources.DiskAvailableBytes >= required {
		return nil, nil
	}
	return &deviceDiskShortage{device.SerialNumber, required, max(resources.DiskAvailableBytes, 0)}, nil
}

func addDiskConfirmation(response map[string]any, shortages []deviceDiskShortage, unknown []string) {
	if len(shortages) == 0 && len(unknown) == 0 {
		return
	}
	serials := append([]string(nil), unknown...)
	reasons := []string{}
	var required, available, shortfall int64
	for _, item := range shortages {
		serials = append(serials, item.SerialNumber)
		required += item.RequiredBytes
		available += item.AvailableBytes
		shortfall += item.RequiredBytes - item.AvailableBytes
		reasons = append(reasons, fmt.Sprintf("算力舱磁盘空间不足，至少需要 %.2f GiB，当前可用 %.2f GiB", float64(item.RequiredBytes)/(1<<30), float64(item.AvailableBytes)/(1<<30)))
	}
	if len(unknown) > 0 {
		reasons = append(reasons, "上次部署因磁盘不足失败，需要清理设备导入残留后继续")
	}
	response["requiresConfirmation"] = true
	response["requiresDiskCleanup"] = true
	response["diskSerialNumbers"] = serials
	response["diskReasons"] = reasons
	response["requiredDiskBytes"] = required
	response["availableDiskBytes"] = available
	response["shortfallDiskBytes"] = shortfall
	if _, ok := response["error"]; !ok {
		response["error"] = "算力舱磁盘空间不足，请确认安全清理后继续"
	}
}

func (s *Server) cleanupDisk(ctx context.Context, uid string, serials []string, force ...bool) error {
	full := len(force) > 0 && force[0]
	caps, err := s.fetchHostCapabilities(ctx, uid)
	if err != nil {
		return err
	}
	if !caps.Capabilities["imageLoadCleanup"] {
		return errors.New("主项目不支持安全磁盘清理，请先更新 AI Pod")
	}
	if full && !caps.Capabilities["imageLoadForceCleanup"] {
		return errors.New("主项目不支持模型数据清理，请先更新 AI Pod")
	}
	seen := map[string]bool{}
	for _, serial := range serials {
		if seen[serial] {
			continue
		}
		seen[serial] = true
		var result ImageCleanupResponse
		if err := s.postHostJSONWithClient(ctx, s.stopClient, "/devices/"+url.PathEscape(serial)+"/images/cleanup", ImageCleanupRequest{Force: full}, uid, &result); err != nil {
			return fmt.Errorf("清理算力舱导入残留失败: %w", err)
		}
	}
	return nil
}

func (s *Server) fetchHostCapabilities(ctx context.Context, uid string) (HostCapabilities, error) {
	response, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/capabilities"), nil, uid)
	if err != nil {
		return HostCapabilities{}, err
	}
	defer response.Body.Close()
	var result HostCapabilities
	if response.StatusCode != http.StatusOK {
		return result, fmt.Errorf("读取主项目能力失败: %s", response.Status)
	}
	err = json.NewDecoder(io.LimitReader(response.Body, 1<<20)).Decode(&result)
	return result, err
}
