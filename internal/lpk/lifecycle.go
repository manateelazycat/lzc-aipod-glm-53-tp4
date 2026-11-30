package lpk

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"sync"
	"time"

	"glm53-exlr8-k4-tp4-platform/internal/config"
)

func (s *Server) preflightRuntimeImage(ctx context.Context, serial, uid string, image RuntimeImageDescriptor) (bool, error) {
	if image.ImageID == "" {
		return false, nil
	}
	response, err := s.doJSON(ctx, http.MethodPost, s.hostPath("/devices/"+url.PathEscape(serial)+"/images/status"), ImageStatusRequest{Image: config.RuntimeImage, ImageID: image.ImageID}, uid)
	if err != nil {
		return false, ctx.Err()
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return false, nil
	}
	var status ImageStatusResponse
	if json.NewDecoder(io.LimitReader(response.Body, 16<<10)).Decode(&status) != nil {
		return false, nil
	}
	return status.Ready && strings.EqualFold(status.ImageID, image.ImageID), nil
}

func protectedProcessIDs(status HostProcessStatus) []string {
	ids := []string{}
	for _, id := range conflictingProcessIDs(status) {
		if id != config.DefaultServiceName && id != config.WorkerServiceName {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)
	return ids
}

func authorizedProtected(status HostProcessStatus, stop bool, authorized []string) bool {
	allowed := map[string]bool{}
	if stop {
		for _, id := range authorized {
			allowed[id] = true
		}
	}
	for _, id := range protectedProcessIDs(status) {
		if !allowed[id] {
			return false
		}
	}
	return true
}

func (s *Server) checkAdmission(w http.ResponseWriter, r *http.Request, devices []Device, uid string, request deployRequest) bool {
	if request.ForceCleanupDisk {
		request.CleanupDisk = true
	}
	settings, _, err := normalizeDeploymentSettings(request)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return false
	}
	autoStart := effectiveAutoStartValue(request.AutoStart)
	protected := map[string]bool{}
	requiresStop, insufficient := false, false
	reasons := []string{}
	unrecoverableMemory := []string{}
	var availableMemory int64
	shortages := []deviceDiskShortage{}
	unknownDisk := []string{}
	for rank, device := range devices {
		var ids []string
		if autoStart {
		status, err := s.fetchProcessStatus(r.Context(), device.SerialNumber, uid)
		if err != nil {
			writeError(w, http.StatusBadGateway, err)
			return false
		}
		ids = conflictingProcessIDs(status)
		requiresStop = requiresStop || len(ids) > 0
		if len(ids) > 0 {
			reasons = append(reasons, device.NameOrSerial()+"：检测到正在运行的模型服务")
		}
		for _, id := range protectedProcessIDs(status) {
			protected[id] = true
		}
		}
		resources, err := s.fetchDeviceResources(r.Context(), device.SerialNumber, uid)
		if err != nil {
			writeError(w, http.StatusBadGateway, err)
			return false
		}
		if !request.localRestart {
			shortage, err := s.inspectDisk(r.Context(), uid, device, resources, diskProfile{settings, rank, devices[0].IP})
			if err != nil {
				writeError(w, http.StatusBadGateway, err)
				return false
			}
			if shortage != nil {
				shortages = append(shortages, *shortage)
			}
			if !resources.DiskAvailableKnown && request.previousDiskFailure {
				unknownDisk = append(unknownDisk, device.SerialNumber)
			}
		}
		if !autoStart {
			if resources.MemoryTotalBytes > 0 && resources.MemoryTotalBytes < dsvMinimumMemoryBytes {
				unrecoverableMemory = append(unrecoverableMemory, fmt.Sprintf("%s：算力舱总内存 %.1f GiB，低于所需 %.0f GiB", device.NameOrSerial(), float64(resources.MemoryTotalBytes)/(1<<30), float64(dsvMinimumMemoryBytes)/(1<<30)))
			}
		} else {
		if resources.MemoryAvailableBytes < dsvMinimumMemoryBytes && len(ids) == 0 {
			if request.localRestart {
				deadline := time.Now().Add(20 * time.Second)
				for resources.MemoryAvailableBytes < dsvMinimumMemoryBytes && time.Now().Before(deadline) {
					select {
					case <-r.Context().Done():
						deadline = time.Time{}
					case <-time.After(250 * time.Millisecond):
						if updated, uerr := s.fetchDeviceResources(r.Context(), device.SerialNumber, uid); uerr == nil {
							resources = updated
						}
					}
				}
			} else {
				select {
				case <-r.Context().Done():
				case <-time.After(250 * time.Millisecond):
					if nextRes, nerr := s.fetchDeviceResources(r.Context(), device.SerialNumber, uid); nerr == nil && nextRes.MemoryAvailableBytes > resources.MemoryAvailableBytes {
						resources = nextRes
						deadline := time.Now().Add(20 * time.Second)
						for resources.MemoryAvailableBytes < dsvMinimumMemoryBytes && time.Now().Before(deadline) {
							select {
							case <-r.Context().Done():
								deadline = time.Time{}
							case <-time.After(500 * time.Millisecond):
								if updated, uerr := s.fetchDeviceResources(r.Context(), device.SerialNumber, uid); uerr == nil {
									resources = updated
								}
							}
						}
					}
				}
			}
		}
		if resources.MemoryAvailableBytes < dsvMinimumMemoryBytes {
			if !insufficient || resources.MemoryAvailableBytes < availableMemory {
				availableMemory = resources.MemoryAvailableBytes
			}
			insufficient = true
			reason := fmt.Sprintf("%s：可用统一内存 %.1f GiB，需要释放至至少 %.0f GiB", device.NameOrSerial(), float64(resources.MemoryAvailableBytes)/(1<<30), float64(dsvMinimumMemoryBytes)/(1<<30))
			reasons = append(reasons, reason)
			if len(ids) == 0 {
				unrecoverableMemory = append(unrecoverableMemory, reason+"；未检测到可停止的模型服务，请检查设备代理版本及其他内存占用")
			}
		}
		}
	}
	if len(unrecoverableMemory) > 0 {
		writeJSON(w, http.StatusConflict, map[string]any{
			"error":                strings.Join(unrecoverableMemory, "；"),
			"memoryInsufficient":   true,
			"insufficientMemory":   true,
			"requiredMemoryBytes":  dsvMinimumMemoryBytes,
			"availableMemoryBytes": availableMemory,
			"requiresConfirmation": false,
			"protectedProcessIds":  []string{},
			"blockReasons":         unrecoverableMemory,
		})
		return false
	}
	ids := []string{}
	for id := range protected {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	allowed := map[string]bool{}
	if request.StopProtected {
		for _, id := range request.ProtectedProcessIDs {
			allowed[id] = true
		}
	}
	blocked := len(ids) > 0 && request.StopProtected && len(allowed) != len(ids)
	for _, id := range ids {
		blocked = blocked || !allowed[id]
	}
	needsDisk := len(shortages) > 0 || len(unknownDisk) > 0
	if blocked || (requiresStop && !request.StopExisting && !request.StopProtected) || (needsDisk && !request.CleanupDisk) {
		response := map[string]any{
			"error":                "请确认停止冲突模型服务后继续",
			"blocked":              blocked,
			"requiresConfirmation": true,
			"requiresStop":         requiresStop,
			"protectedProcessIds":  ids,
			"blockReasons":         []string{"停止现有模型将中断正在处理的请求"},
			"reasons":              reasons,
			"memoryInsufficient":   insufficient,
			"serialNumbers": func() []string {
				out := []string{}
				for _, d := range devices {
					out = append(out, d.SerialNumber)
				}
				return out
			}(),
		}
		if insufficient {
			response["error"] = "可用统一内存不足，是否停止现有模型释放内存并自动继续部署？"
			response["insufficientMemory"] = true
			response["requiredMemoryBytes"] = dsvMinimumMemoryBytes
			response["availableMemoryBytes"] = availableMemory
		}
		if needsDisk {
			if !blocked && !(requiresStop && !request.StopExisting && !request.StopProtected) {
				response["error"] = "算力舱磁盘空间不足，请确认安全清理后继续"
				response["blockReasons"] = []string{}
			} else {
				response["error"] = "部署前需要停止冲突服务并安全清理磁盘，请确认后继续"
			}
		}
		addDiskConfirmation(response, shortages, unknownDisk)
		writeJSON(w, http.StatusConflict, response)
		return false
	}
	if needsDisk && request.CleanupDisk {
		targets := append([]string(nil), unknownDisk...)
		for _, item := range shortages {
			targets = append(targets, item.SerialNumber)
		}
		if err := s.cleanupDisk(r.Context(), uid, targets, request.ForceCleanupDisk); err != nil {
			writeError(w, http.StatusBadGateway, err)
			return false
		}
		remaining := []deviceDiskShortage{}
		for rank, device := range devices {
			resources, err := s.fetchDeviceResources(r.Context(), device.SerialNumber, uid)
			if err != nil {
				writeError(w, http.StatusBadGateway, err)
				return false
			}
			item, err := s.inspectDisk(r.Context(), uid, device, resources, diskProfile{settings, rank, devices[0].IP})
			if err != nil {
				writeError(w, http.StatusBadGateway, err)
				return false
			}
			if item != nil {
				remaining = append(remaining, *item)
			}
		}
		if len(remaining) > 0 {
			response := map[string]any{"error": "安全清理后空间仍不足，是否删除所选算力舱上的其他模型和本地数据后继续部署？", "blocked": false}
			addDiskConfirmation(response, remaining, nil)
			response["requiresForceDiskCleanup"] = true
			response["diskCleanupDeletesModels"] = true
			if request.ForceCleanupDisk {
				response["error"] = "模型数据清理后空间仍不足，请清理其他文件或扩容"
				response["requiresConfirmation"] = false
			}
			writeJSON(w, http.StatusConflict, response)
			return false
		}
	}
	return true
}

func (s *Server) requireSelectiveProcessStop(ctx context.Context, uid string) error {
	response, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/capabilities"), nil, uid)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	var caps HostCapabilities
	if response.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(response.Body, 1<<20)).Decode(&caps) != nil || !caps.Capabilities["selectiveProcessStop"] {
		return errors.New("主项目不支持选择性停止模型服务，请先更新 AI Pod")
	}
	return nil
}

func (s *Server) ensureDeploymentResources(ctx context.Context, devices []Device, record DeploymentRecord, progress ...func(string)) error {
	var emit func(string)
	if len(progress) > 0 {
		emit = progress[0]
	}
	stops := make([][]string, len(devices))
	for i, device := range devices {
		status, err := s.fetchProcessStatus(ctx, device.SerialNumber, record.UserID)
		if err != nil {
			return fmt.Errorf("检查已有模型服务失败: %w", err)
		}
		resources, resourceErr := s.fetchDeviceResources(ctx, device.SerialNumber, record.UserID)
		if resourceErr != nil {
			return resourceErr
		}
		if resources.MemoryAvailableBytes >= dsvMinimumMemoryBytes {
			for serviceID := range status.Services {
				if serviceID != config.DefaultServiceName && serviceID != config.WorkerServiceName {
					delete(status.Services, serviceID)
				}
			}
			status.OllamaPs = nil
		}
		if !authorizedProtected(status, record.StopProtected, record.ProtectedProcessIDs) {
			return errors.New("检测到新的受保护模型服务，请重新确认停止")
		}
		ids := conflictingProcessIDs(status)
		if len(ids) > 0 && !record.StopExisting && !record.StopProtected {
			return errors.New("检测到新的模型服务，请重新确认停止")
		}
		stops[i] = ids
	}
	for i, device := range devices {
		if err := ctx.Err(); err != nil {
			return err
		}
		if len(stops[i]) > 0 {
			if err := s.requireSelectiveProcessStop(ctx, record.UserID); err != nil {
				return err
			}
			if emit != nil {
				emit(fmt.Sprintf("准备完成，向 %s 提交已确认服务的选择性停止请求: %v", device.NameOrSerial(), stops[i]))
			}
			if err := s.postHostJSONWithClient(ctx, s.stopClient, "/devices/"+url.PathEscape(device.SerialNumber)+"/process/stop", ProcessStopRequest{PackageIDs: stops[i]}, record.UserID, nil); err != nil {
				return fmt.Errorf("%s 选择性停止请求失败，未启动新推理: %w", device.NameOrSerial(), err)
			}
			if emit != nil {
				emit(device.NameOrSerial() + " 选择性停止请求已返回，随后核实实际进程退出与内存释放")
			}
		}
	}
	wait, cancel := context.WithTimeout(ctx, 120*time.Second)
	defer cancel()
	return s.waitForStoppedResources(wait, devices, record.UserID, stops, time.Second, emit)
}

func (s *Server) acquireDeviceSwitch(ctx context.Context, devices []Device) (func(), error) {
	serials := []string{}
	seen := map[string]bool{}
	for _, device := range devices {
		if device.SerialNumber == "" || seen[device.SerialNumber] {
			return nil, errors.New("invalid device switching cluster")
		}
		seen[device.SerialNumber] = true
		serials = append(serials, device.SerialNumber)
	}
	sort.Strings(serials)
	locks := []chan struct{}{}
	s.mu.Lock()
	if s.deviceSwitchLocks == nil {
		s.deviceSwitchLocks = map[string]chan struct{}{}
	}
	for _, serial := range serials {
		lock := s.deviceSwitchLocks[serial]
		if lock == nil {
			lock = make(chan struct{}, 1)
			lock <- struct{}{}
			s.deviceSwitchLocks[serial] = lock
		}
		locks = append(locks, lock)
	}
	s.mu.Unlock()
	acquired := []chan struct{}{}
	var once sync.Once
	release := func() {
		once.Do(func() {
			for index := len(acquired) - 1; index >= 0; index-- {
				acquired[index] <- struct{}{}
			}
		})
	}
	for _, lock := range locks {
		select {
		case <-ctx.Done():
			release()
			return nil, ctx.Err()
		case <-lock:
			acquired = append(acquired, lock)
		}
	}
	if err := ctx.Err(); err != nil {
		release()
		return nil, err
	}
	return release, nil
}

func (s *Server) waitForStoppedResources(ctx context.Context, devices []Device, uid string, stops [][]string, poll time.Duration, emit func(string)) error {
	if len(devices) != len(stops) || poll <= 0 {
		return errors.New("invalid resource-release wait plan")
	}
	last := "尚未取得停止后的进程与内存状态"
	lastNodes := make([]string, len(devices))
	for {
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("等待模型进程退出及统一内存释放终止: %w；最后状态: %s", err, last)
		}
		ready := true
		rows := []string{}
		for rank, device := range devices {
			remaining := []string{}
			if len(stops[rank]) > 0 {
				status, err := s.fetchProcessStatus(ctx, device.SerialNumber, uid)
				if err != nil {
					ready = false
					rows = append(rows, device.NameOrSerial()+" 进程查询失败: "+err.Error()+"；上次有效状态: "+lastNodes[rank])
					continue
				}
				active := map[string]bool{}
				for id := range status.Services {
					active[id] = true
				}
				for _, process := range status.OllamaPs {
					active[process.PackageID] = true
				}
				for _, id := range stops[rank] {
					if active[id] {
						remaining = append(remaining, id)
					}
				}
			}
			resources, err := s.fetchDeviceResources(ctx, device.SerialNumber, uid)
			if err != nil {
				ready = false
				rows = append(rows, device.NameOrSerial()+" 内存查询失败: "+err.Error()+"；上次有效状态: "+lastNodes[rank])
				continue
			}
			ready = ready && len(remaining) == 0 && resources.MemoryAvailableBytes >= dsvMinimumMemoryBytes
			lastNodes[rank] = fmt.Sprintf("%s：未退出进程=%v，可用 %.1f GiB / 所需 %.0f GiB", device.NameOrSerial(), remaining,
				float64(resources.MemoryAvailableBytes)/(1<<30), float64(dsvMinimumMemoryBytes)/(1<<30))
			rows = append(rows, lastNodes[rank])
		}
		last = strings.Join(rows, "；")
		if ready {
			return ctx.Err()
		}
		if emit != nil {
			remaining := 0
			if deadline, ok := ctx.Deadline(); ok {
				remaining = int(time.Until(deadline).Seconds()) + 1
			}
			emit(fmt.Sprintf("准备完成，正在等待已确认模型进程退出及统一内存释放（剩余 %d 秒）：%s", remaining, last))
		}
		timer := time.NewTimer(poll)
		select {
		case <-ctx.Done():
			timer.Stop()
		case <-timer.C:
		}
	}
}

func (s *Server) resumeDeployment(w http.ResponseWriter, r *http.Request, id, uid string, restart bool, cleanup ...bool) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var request deployRequest
	if r.Body != nil {
		if err := decodeJSON(r, &request); err != nil && !errors.Is(err, io.EOF) {
			writeError(w, http.StatusBadRequest, err)
			return
		}
	}
	if len(cleanup) > 0 && cleanup[0] {
		request.CleanupDisk = true
	}
	s.deploymentStartMu.Lock()
	defer s.deploymentStartMu.Unlock()
	s.mu.RLock()
	record, ok := s.records[id]
	if !ok || record.UserID != uid {
		s.mu.RUnlock()
		writeError(w, http.StatusNotFound, errors.New("deployment not found"))
		return
	}
	saved := cloneDeploymentRecord(record)
	for _, serial := range saved.SerialNumbers {
		if active := s.activeDeploymentLocked(uid, serial); active != nil {
			s.mu.RUnlock()
			writeError(w, http.StatusConflict, errors.New("算力舱已有部署任务，请等待任务退出"))
			return
		}
	}
	s.mu.RUnlock()
	expected := "failed"
	if restart {
		expected = "stopped"
	}
	if !restart && saved.Status == "canceled" {
		expected = "canceled"
	}
	if saved.Status != expected {
		writeError(w, http.StatusConflict, fmt.Errorf("deployment must be %s", expected))
		return
	}
	if len(saved.SerialNumbers) != dsvRequiredDevices {
		writeError(w, http.StatusConflict, errors.New("部署记录缺少四机拓扑信息"))
		return
	}
	devices, statusCode, err := s.resolveDeploymentDevices(r.Context(), uid, saved.SerialNumbers)
	if err != nil {
		writeError(w, statusCode, err)
		return
	}
	request.Benchmark = saved.Benchmark
	request.localRestart = restart
	if restart {
		request.AutoStart = boolPtr(true)
	} else if request.AutoStart == nil {
		request.AutoStart = saved.AutoStart
	}
	request.previousDiskFailure = saved.DiskSpaceFailure || isDiskSpaceFailure(saved.Error)
	if restart {
		for rank, device := range devices {
			ready, err := s.preflightRuntimeImage(r.Context(), device.SerialNumber, uid, runtimeImageDescriptor())
			if err != nil {
				writeError(w, http.StatusBadGateway, err)
				return
			}
			if !ready {
				request.localRestart = false
				break
			}
			status, err := s.fetchDeviceModelStatus(r.Context(), device.SerialNumber, uid, saved.ModelProvider, false, rank)
			if err != nil {
				writeError(w, http.StatusBadGateway, err)
				return
			}
			if !status.Ready {
				request.localRestart = false
				break
			}
		}
	}
	if !s.checkAdmission(w, r, devices, uid, request) {
		return
	}
	settings, _, err := normalizeDeploymentSettings(deployRequest{
		Mode:          saved.Mode,
		Concurrency:   saved.Concurrency,
		ContextLength: saved.ContextLength,
		Parameters:    map[string]any{"modelProvider": saved.ModelProvider},
	})
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	s.mu.Lock()
	current, ok := s.records[id]
	if !ok || current.UserID != uid || current.Status != expected {
		s.mu.Unlock()
		writeError(w, http.StatusConflict, errors.New("deployment state changed"))
		return
	}
	if _, running := s.cancelFuncs[id]; running {
		s.mu.Unlock()
		writeError(w, http.StatusConflict, errors.New("上一部署任务尚未退出，请稍后重试"))
		return
	}
	for _, device := range devices {
		if active := s.activeDeploymentLocked(uid, device.SerialNumber); active != nil {
			s.mu.Unlock()
			writeError(w, http.StatusConflict, errors.New("算力舱已有部署任务"))
			return
		}
	}
	resetDeploymentRecord(current, devices, settings, request, uid)
	current.Logs = append(append([]DeploymentLog(nil), saved.Logs...), current.Logs...)
	current.RestartOnly = request.localRestart
	if restart {
		current.Status = "starting"
		current.Stage = "checking"
		if request.localRestart {
			current.Message = "检查设备本地制品后启动模型"
		} else {
			current.Message = "本地制品缺失，准备全部制品后启动模型"
		}
	}
	if err := s.flushLocked(); err != nil {
		*current = saved
		s.mu.Unlock()
		writeError(w, http.StatusInternalServerError, err)
		return
	}
	response := cloneDeploymentRecord(current)
	s.queueDeploymentLocked(id)
	s.mu.Unlock()
	writeJSON(w, http.StatusAccepted, response)
}

func (s *Server) enrichResources(ctx context.Context, records []DeploymentRecord, uid string) {
	var wait sync.WaitGroup
	slots := make(chan struct{}, 4)
	for i := range records {
		records[i].DiskUsageEstimated = true
		if isDeploymentActive(records[i].Status) {
			continue
		}
		wait.Add(1)
		go func(i int) {
			defer wait.Done()
			select {
			case slots <- struct{}{}:
			case <-ctx.Done():
				return
			}
			defer func() { <-slots }()
			ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
			defer cancel()
			record := &records[i]
			record.MemoryUsageBytes, record.DiskUsageBytes, record.ReclaimableBytes = 0, 0, 0
			record.DiskUsageEstimated = false
			for rank, serial := range record.SerialNumbers {
				if rank >= dsvRequiredDevices {
					break
				}
				service := serviceIDForRank(rank)
				if status, err := s.fetchProcessStatus(ctx, serial, uid); err == nil {
					record.MemoryUsageBytes += int64(status.Services[service].MemoryUsage)
				}
				if models, err := s.fetchDeviceModelStatus(ctx, serial, uid, record.ModelProvider, false, rank); err == nil && models.Ready {
					if _, size, err := modelArtifacts(record.ModelProvider, rank); err == nil {
						record.DiskUsageBytes += size
					} else {
						record.DiskUsageEstimated = true
					}
				} else {
					record.DiskUsageEstimated = true
				}
				response, err := s.doJSON(ctx, http.MethodGet, s.hostPath("/devices/"+url.PathEscape(serial)+"/services/"+url.PathEscape(service)+"/resources"), nil, uid)
				if err != nil {
					record.DiskUsageEstimated = true
					continue
				}
				var usage HostServiceResourceUsage
				if response.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(response.Body, 1<<20)).Decode(&usage) != nil {
					record.DiskUsageEstimated = true
				} else {
					record.DiskUsageBytes += usage.DiskUsageBytes
					record.ReclaimableBytes += usage.ReclaimableBytes
					record.DiskUsageEstimated = record.DiskUsageEstimated || usage.Estimated
				}
				response.Body.Close()
			}
		}(i)
	}
	wait.Wait()
}
