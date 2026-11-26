package lpk

import (
	"glm53-exlr8-k4-tp4-platform/internal/ranklayout"
	"errors"
	"io"
	"os"
	"path/filepath"
)

type assembledArtifactReader struct {
	io.Reader
	files []*os.File
}

func (r *assembledArtifactReader) Close() error {
	var result error
	for _, file := range r.files {
		if err := file.Close(); err != nil {
			result = err
		}
	}
	return result
}

// Streams exact concatenated parts (.part0 + .part1) directly to Host/Agent
// without creating any merged temporary file on control plane or device.
func openArtifactInput(root string, file ArtifactFile) (io.ReadCloser, error) {
	if file.Recipe != "" {
		allowed := map[string]int64{}
		for _, part := range file.Parts {
			role := part.SourceRole
			if role == "" {
				role = filepath.Base(root)
			}
			allowed[role+"/"+part.Name] = part.Size
		}
		base := filepath.Dir(root)
		return ranklayout.Open(base, filepath.Join(base, file.Recipe), file.Name, file.Size, file.SHA256, allowed)
	}
	if len(file.Parts) == 0 {
		return os.Open(filepath.Join(root, file.Name))
	}
	result := &assembledArtifactReader{}
	fail := func(err error) (io.ReadCloser, error) {
		result.Close()
		return nil, err
	}
	readers := []io.Reader{}
	var size int64
	for _, part := range file.Parts {
		if filepath.Base(part.Name) != part.Name || part.Name == "." || part.Name == ".." {
			return fail(errors.New("invalid rank part name"))
		}
		input, err := os.Open(filepath.Join(root, part.Name))
		if err != nil {
			return fail(err)
		}
		result.files = append(result.files, input)
		stat, err := input.Stat()
		if err != nil {
			return fail(err)
		}
		if !stat.Mode().IsRegular() || stat.Size() != part.Size {
			return fail(errors.New("verified rank part changed size"))
		}
		size += part.Size
		readers = append(readers, io.LimitReader(input, part.Size))
	}
	if size != file.Size {
		return fail(errors.New("rank part sizes disagree with original rank file"))
	}
	result.Reader = io.MultiReader(readers...)
	return result, nil
}
