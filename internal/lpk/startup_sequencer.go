package lpk

import (
	"context"
	"strings"
	"sync"
	"time"
)

const startupPhaseMinVisible = 2500 * time.Millisecond

var startupPhaseOrder = []string{
	"starting",
	"loading_weights",
	"initializing_kv",
	"compiling_kernels",
	"health_check",
}

type startupPhaseSequencer struct {
	ctx   context.Context
	dwell time.Duration
	emit  func(HostServiceDeployStatus)

	mu        sync.Mutex
	serviceID string
	lastStage string
	lastAt    time.Time
}

func newStartupPhaseSequencer(ctx context.Context, emit func(HostServiceDeployStatus)) *startupPhaseSequencer {
	return newStartupPhaseSequencerWithDwell(ctx, startupPhaseMinVisible, emit)
}

func newStartupPhaseSequencerWithDwell(ctx context.Context, dwell time.Duration, emit func(HostServiceDeployStatus)) *startupPhaseSequencer {
	if ctx == nil {
		ctx = context.Background()
	}
	if dwell < 0 {
		dwell = 0
	}
	return &startupPhaseSequencer{ctx: ctx, dwell: dwell, emit: emit}
}

func (s *startupPhaseSequencer) Publish(status HostServiceDeployStatus) {
	if s == nil || s.emit == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if status.ServiceID != "" {
		s.serviceID = status.ServiceID
	}
	stage := sequencedStartupStage(status)
	if startupStageRank(stage) == 0 {
		s.emit(status)
		return
	}
	s.publishStartup(status, stage)
}

func (s *startupPhaseSequencer) publishStartup(status HostServiceDeployStatus, stage string) {
	targetRank := startupStageRank(stage)
	previousRank := startupStageRank(s.lastStage)
	if previousRank > 0 && targetRank < previousRank {
		return
	}
	if previousRank == 0 {
		for rank := 1; rank < targetRank; rank++ {
			if !s.waitForMinimumDwell() {
				return
			}
			s.emitSynthetic(startupPhaseOrder[rank-1], status)
		}
		if !s.waitForMinimumDwell() {
			return
		}
		s.emitCurrent(status, stage)
		return
	}
	if targetRank == previousRank {
		s.emit(status)
		return
	}
	for rank := previousRank + 1; rank < targetRank; rank++ {
		if !s.waitForMinimumDwell() {
			return
		}
		s.emitSynthetic(startupPhaseOrder[rank-1], status)
	}
	if !s.waitForMinimumDwell() {
		return
	}
	s.emitCurrent(status, stage)
}

func (s *startupPhaseSequencer) Finish() bool {
	if s == nil || s.emit == nil {
		return true
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	status := startupPhaseStatus("health_check", 100)
	status.ServiceID = s.serviceID
	stage := sequencedStartupStage(status)
	s.publishStartup(status, stage)
	return s.waitForMinimumDwell()
}

func (s *startupPhaseSequencer) waitForMinimumDwell() bool {
	if s.lastAt.IsZero() {
		return true
	}
	remaining := s.dwell - time.Since(s.lastAt)
	if remaining <= 0 {
		return true
	}
	timer := time.NewTimer(remaining)
	defer timer.Stop()
	select {
	case <-s.ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

func (s *startupPhaseSequencer) emitSynthetic(stage string, source HostServiceDeployStatus) {
	local := 1
	if stage == "starting" {
		local = 0
	}
	s.emitCurrent(startupPhaseStatusFrom(stage, local, source), stage)
}

func (s *startupPhaseSequencer) emitCurrent(status HostServiceDeployStatus, stage string) {
	status.Stage = stage
	if status.ServiceID == "" {
		status.ServiceID = s.serviceID
	}
	s.emit(status)
	s.lastStage = stage
	s.lastAt = time.Now()
}

func sequencedStartupStage(status HostServiceDeployStatus) string {
	stage := startupStageName(status.Stage)
	if stage != "" {
		return stage
	}
	state := strings.ToLower(strings.TrimSpace(status.Status))
	if state == "failed" || state == "error" || state == "canceled" || state == "cancelled" {
		return ""
	}
	switch strings.ToLower(strings.TrimSpace(status.Stage)) {
	case "failed", "error", "canceled", "cancelled":
		return ""
	case "completed", "complete", "ready", "succeeded", "waiting":
		return "health_check"
	}
	if state == "complete" || state == "completed" || state == "succeeded" {
		return "health_check"
	}
	lower := strings.ToLower(strings.TrimSpace(status.Message + " " + status.CurrentLayer))
	return explicitServiceStartupPhase(status.Stage, lower)
}

func startupStageName(stage string) string {
	switch strings.ToLower(strings.TrimSpace(stage)) {
	case "starting", "loading_weights", "initializing_kv", "compiling_kernels", "health_check":
		return strings.ToLower(strings.TrimSpace(stage))
	default:
		return ""
	}
}

func startupStageRank(stage string) int {
	for index, candidate := range startupPhaseOrder {
		if candidate == stage {
			return index + 1
		}
	}
	return 0
}

func startupPhaseStatus(stage string, local int) HostServiceDeployStatus {
	return startupPhaseStatusFrom(stage, local, HostServiceDeployStatus{})
}

func startupPhaseStatusFrom(stage string, local int, source HostServiceDeployStatus) HostServiceDeployStatus {
	base, span := progressServiceStart, progressServiceStartSpan
	message := "启动AI模型"
	switch stage {
	case "loading_weights":
		base, span, message = progressWeightsStart, progressWeightsSpan, "加载AI模型权重"
	case "initializing_kv":
		base, span, message = progressKVStart, progressKVSpan, "初始化 KV Cache"
	case "compiling_kernels":
		base, span, message = progressKernelStart, progressKernelSpan, "编译 CUDA 内核"
	case "health_check":
		base, span, message = progressHealthStart, progressHealthSpan, "等待模型服务健康检查"
	}
	if local < 0 {
		local = 0
	}
	if local > 100 {
		local = 100
	}
	progress := progressRange(base, span, local)
	if progress >= 100 {
		progress = 99
	}
	return HostServiceDeployStatus{
		ServiceID:         source.ServiceID,
		Stage:             stage,
		Status:            "estimated",
		Progress:          progress,
		AggregateProgress: true,
		PhaseProgress:     local,
		Estimated:         true,
		Message:           message,
		StartedAt:         source.StartedAt,
	}
}
