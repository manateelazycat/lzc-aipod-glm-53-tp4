package lpk

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestDeployWithoutStartMultiNode(t *testing.T) {
	fakeHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/model-host/v1/devices":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"devices": []map[string]any{
					{"serialNumber": "thor-1", "name": "thor-1", "model": "NVIDIA Jetson AGX Thor", "ip": "192.168.1.124", "online": true},
					{"serialNumber": "thor-2", "name": "thor-2", "model": "NVIDIA Jetson AGX Thor", "ip": "192.168.1.104", "online": true},
				},
			})
		case "/model-host/v1/devices/thor-1/resources":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"memoryTotalBytes":     int64(128) << 30,
				"memoryAvailableBytes": int64(2) << 30,
				"diskAvailableBytes":   int64(900) << 30,
				"diskAvailableKnown":   true,
			})
		case "/model-host/v1/devices/thor-1/process/status":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"services": map[string]any{"busy-other-llm": map[string]any{"memoryUsage": int64(80) << 30}},
			})
		default:
			_ = json.NewEncoder(w).Encode(map[string]any{"ready": true})
		}
	}))
	defer fakeHost.Close()

	srv, err := NewServer(fakeHost.URL, t.TempDir())
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()

	// 1. Descriptor advertises deployWithoutStart=true
	rr := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/api/v1/descriptor", nil))
	if rr.Code != http.StatusOK {
		t.Fatalf("descriptor status=%d", rr.Code)
	}
	var desc map[string]any
	_ = json.Unmarshal(rr.Body.Bytes(), &desc)
	caps, _ := desc["capabilities"].(map[string]any)
	if v, _ := caps["deployWithoutStart"].(bool); !v {
		t.Fatalf("missing deployWithoutStart in capabilities: %+v", caps)
	}

	// 2. Requirements with autoStart=true on busy Thor reports conflict/insufficient memory
	reqTrue := httptest.NewRequest(http.MethodGet, "/api/v1/deployments/requirements?serialNumber=thor-1&autoStart=true", nil)
	reqTrue.Header.Set("X-HC-User-ID", "u1")
	rrTrue := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rrTrue, reqTrue)
	if rrTrue.Code != http.StatusOK {
		t.Fatalf("requirements(true) status=%d body=%s", rrTrue.Code, rrTrue.Body.String())
	}
	var pfTrue map[string]any
	_ = json.Unmarshal(rrTrue.Body.Bytes(), &pfTrue)
	if pfTrue["requiresStop"] != true && pfTrue["blocked"] != true {
		t.Fatalf("expected busy Thor to require stop/block when autoStart=true: %+v", pfTrue)
	}

	// 3. Requirements with autoStart=false on busy Thor skips dynamic memory/process stop
	reqFalse := httptest.NewRequest(http.MethodGet, "/api/v1/deployments/requirements?serialNumber=thor-1&autoStart=false", nil)
	reqFalse.Header.Set("X-HC-User-ID", "u1")
	rrFalse := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rrFalse, reqFalse)
	if rrFalse.Code != http.StatusOK {
		t.Fatalf("requirements(false) status=%d body=%s", rrFalse.Code, rrFalse.Body.String())
	}
	var pfFalse map[string]any
	_ = json.Unmarshal(rrFalse.Body.Bytes(), &pfFalse)
	if pfFalse["requiresStop"] == true || pfFalse["blocked"] == true || pfFalse["memoryInsufficient"] == true {
		t.Fatalf("expected busy Thor to pass preflight when autoStart=false: %+v", pfFalse)
	}
}
