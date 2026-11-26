package lpk

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"glm53-exlr8-k4-tp4-platform/internal/config"
)

func TestDescriptorAndComposeForFourNodes(t *testing.T) {
	srv, err := NewServer("http://127.0.0.1:40794", t.TempDir())
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()

	req := httptest.NewRequest(http.MethodGet, "/api/v1/descriptor", nil)
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("descriptor status = %d: %s", rec.Code, rec.Body.String())
	}

	var desc Descriptor
	if err := json.Unmarshal(rec.Body.Bytes(), &desc); err != nil {
		t.Fatalf("decode descriptor: %v", err)
	}
	if desc.Package != "cloud.lazycat.aipod.glm-53-exlr8-k4-tp4" {
		t.Fatalf("unexpected package: %s", desc.Package)
	}
	if desc.Model.RequiredDevices != 4 {
		t.Fatalf("requiredDevices = %d, want 4", desc.Model.RequiredDevices)
	}
	if desc.Model.ContextLength != 442354 {
		t.Fatalf("contextLength = %d, want 442354", desc.Model.ContextLength)
	}
	if !desc.Capabilities["multiMachine"] || !desc.Capabilities["piAgentConfig"] || !desc.Capabilities["runtimeModelDownload"] {
		t.Fatalf("expected multiMachine + piAgentConfig + runtimeModelDownload enabled: %+v", desc.Capabilities)
	}
	if desc.RuntimeImage.CDNURL != "" {
		t.Fatalf("CDNURL must be empty")
	}

	sig := strings.Repeat("a", 64)
	for rank := 0; rank < 4; rank++ {
		raw, err := composeForNode(
			rank,
			8,
			442354,
			"/var/lib/lzc-ai-agent/data/cloud.lazycat.aipod.glm-53-exlr8-k4-tp4/models",
			"modelscope",
			"192.168.1.124",
			"192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4",
			sig,
			sig,
		)
		if err != nil {
			t.Fatalf("composeForNode rank %d: %v", rank, err)
		}
		text := string(raw)
		if !strings.Contains(text, `"/dev/mgbe_zc:/dev/mgbe_zc"`) {
			t.Fatalf("rank %d compose missing /dev/mgbe_zc device", rank)
		}
		if !strings.Contains(text, `"/opt/tmr:/opt/tmr:ro"`) {
			t.Fatalf("rank %d compose missing /opt/tmr:ro mount", rank)
		}
		if !strings.Contains(text, `SERVED_NAME: "GLM-5.3-EXLR8-K4-TP4"`) {
			t.Fatalf("rank %d compose missing SERVED_NAME", rank)
		}
		if !strings.Contains(text, `:/dflash2:ro"`) {
			t.Fatalf("rank %d compose missing /dflash2:ro mount", rank)
		}
	}
}

func TestAssembledArtifactMultiReader(t *testing.T) {
	dir := t.TempDir()
	p0 := []byte("hello-tp4-")
	p1 := []byte("world-exlr8!")
	if err := os.WriteFile(filepath.Join(dir, "rank0.part0"), p0, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "rank0.part1"), p1, 0o600); err != nil {
		t.Fatal(err)
	}
	af := ArtifactFile{
		Name: "rank0.bin",
		Size: int64(len(p0) + len(p1)),
		Parts: []ArtifactFile{
			{Name: "rank0.part0", Size: int64(len(p0))},
			{Name: "rank0.part1", Size: int64(len(p1))},
		},
	}
	rc, err := openArtifactInput(dir, af)
	if err != nil {
		t.Fatalf("openArtifactInput: %v", err)
	}
	defer rc.Close()
	var buf bytes.Buffer
	if _, err := buf.ReadFrom(rc); err != nil {
		t.Fatalf("ReadFrom: %v", err)
	}
	if buf.String() != "hello-tp4-world-exlr8!" {
		t.Fatalf("got %q", buf.String())
	}
	if serviceIDForRank(0) != config.DefaultServiceName || serviceIDForRank(3) != config.WorkerServiceName {
		t.Fatalf("unexpected serviceIDForRank mapping")
	}
}

func TestLockedModelArtifactsPerRank(t *testing.T) {
	for _, provider := range []string{"modelscope", "huggingface"} {
		for rank := 0; rank < 4; rank++ {
			arts, total, err := modelArtifacts(provider, rank)
			if err != nil {
				t.Fatalf("modelArtifacts(%s, %d): %v", provider, rank, err)
			}
			if total <= 0 || len(arts["common"]) == 0 || len(arts["dflash2"]) == 0 {
				t.Fatalf("unexpected role visibility for rank %d (%s): %+v", rank, provider, arts)
			}
			rankRole := "rank" + string(rune('0'+rank))
			if len(arts[rankRole]) == 0 {
				t.Fatalf("rank %d missing %s role", rank, rankRole)
			}
			for other := 0; other < 4; other++ {
				if other == rank {
					continue
				}
				otherRole := "rank" + string(rune('0'+other))
				if len(arts[otherRole]) != 0 {
					t.Fatalf("rank %d should not receive %s role", rank, otherRole)
				}
			}
		}
	}
}
