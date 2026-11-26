package lpk

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"net/url"
	"strings"
	"time"

	"glm53-exlr8-k4-tp4-platform/internal/config"
)

func serviceIDForRank(rank int) string {
	if rank == 0 {
		return config.DefaultServiceName
	}
	return config.WorkerServiceName
}

func preparedCacheKey(compose []byte) string {
	_, tail, ok := strings.Cut(string(compose), "${LZC_AGENT_CACHE_DIR}/")
	if !ok {
		return ""
	}
	key, _, _ := strings.Cut(tail, "/")
	key = strings.TrimPrefix(key, "cold-")
	if validSHA256(key) {
		return key
	}
	return ""
}

func cacheRequestForCompose(compose []byte, rank int) CacheExportRequest {
	_, tail, ok := strings.Cut(string(compose), "${LZC_AGENT_CACHE_DIR}/")
	if !ok {
		return CacheExportRequest{}
	}
	fingerprint, _, _ := strings.Cut(tail, "/")
	fingerprint = strings.TrimPrefix(fingerprint, "cold-")
	return CacheExportRequest{
		StoragePath:        strings.Trim(NetworkDriveDisplay, "/"),
		ServiceID:          serviceIDForRank(rank),
		Name:               fmt.Sprintf("glm-5.3-exlr8-k4-thor-tp4-rank%d-%s.tar.gz", rank, fingerprint),
		Fingerprint:        fingerprint,
		RuntimeImageSHA256: runtimeImageIdentitySHA256(runtimeImageDescriptor()),
	}
}

func composeWithRestoredCache(compose []byte, request CacheExportRequest, restored bool) []byte {
	if !restored || !validSHA256(request.Fingerprint) {
		return compose
	}
	return []byte(strings.ReplaceAll(string(compose), "${LZC_AGENT_CACHE_DIR}/cold-"+request.Fingerprint+"/", "${LZC_AGENT_CACHE_DIR}/"+request.Fingerprint+"/"))
}

func validSHA256(value string) bool {
	if len(value) != 64 {
		return false
	}
	_, err := hex.DecodeString(value)
	return err == nil
}

func cacheMatches(artifact RuntimeCacheArtifact, request CacheExportRequest) bool {
	return artifact.Name == request.Name &&
		artifact.Size > 0 &&
		validSHA256(artifact.SHA256) &&
		artifact.Fingerprint == request.Fingerprint &&
		validSHA256(artifact.Fingerprint) &&
		artifact.RuntimeImageSHA256 == request.RuntimeImageSHA256 &&
		artifact.LayoutVersion == 1
}

func (s *Server) restoreRuntimeCache(ctx context.Context, uid, serial string, request CacheExportRequest) (bool, error) {
	if !validSHA256(request.Fingerprint) || !validSHA256(request.RuntimeImageSHA256) {
		return false, errors.New("编译缓存指纹无效")
	}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	var lookup RuntimeCacheLookupResponse
	if err := s.postHostJSONWithClient(ctx, s.deploymentClient, "/runtime-caches/lookup", RuntimeCacheLookupRequest{
		StoragePath:        request.StoragePath,
		ServiceID:          request.ServiceID,
		Names:              []string{request.Name},
		Fingerprint:        request.Fingerprint,
		RuntimeImageSHA256: request.RuntimeImageSHA256,
	}, uid, &lookup); err != nil {
		return false, err
	}
	for _, artifact := range lookup.Caches {
		if !cacheMatches(artifact, request) {
			continue
		}
		var restored CacheRestoreResponse
		err := s.postHostJSONWithClient(ctx, s.deploymentClient, "/devices/"+url.PathEscape(serial)+"/cache/restore", CacheRestoreRequest{
			StoragePath:        request.StoragePath,
			ServiceID:          request.ServiceID,
			Name:               artifact.Name,
			Size:               artifact.Size,
			SHA256:             artifact.SHA256,
			Fingerprint:        artifact.Fingerprint,
			RuntimeImageSHA256: artifact.RuntimeImageSHA256,
		}, uid, &restored)
		if err != nil {
			return false, err
		}
		if !restored.Restored && !restored.Reused {
			return false, errors.New("主项目未确认编译缓存恢复完成")
		}
		return true, nil
	}
	return false, nil
}

func (s *Server) exportRuntimeCache(ctx context.Context, uid, serial string, request CacheExportRequest) error {
	if !validSHA256(request.Fingerprint) || !validSHA256(request.RuntimeImageSHA256) {
		return errors.New("编译缓存指纹无效")
	}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	var response CacheExportResponse
	if err := s.postHostJSONWithClient(ctx, s.deploymentClient, "/devices/"+url.PathEscape(serial)+"/cache/export", request, uid, &response); err != nil {
		return err
	}
	if (!response.Exported && !response.Reused) || !cacheMatches(response.RuntimeCacheArtifact, request) {
		return errors.New("主项目返回的编译缓存身份不匹配")
	}
	return nil
}
