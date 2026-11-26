package lpk

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"path/filepath"
	"strings"
)

const modelManifestSchema = "model-host.runtime-model-manifest.v1"

type runtimeModelManifest struct {
	Schema    string                 `json:"schema"`
	Integrity string                 `json:"integrity"`
	Models    []runtimeManifestModel `json:"models"`
}

type runtimeManifestModel struct {
	Role        string                                    `json:"role"`
	StageOnly   bool                                      `json:"stageOnly,omitempty"`
	Ranks       []int                                     `json:"ranks,omitempty"`
	Assemblies  []runtimeManifestAssembly                 `json:"assemblies,omitempty"`
	Destination string                                    `json:"destination"`
	Sources     map[string]RuntimeModelProviderDescriptor `json:"sources"`
	Files       []runtimeManifestFile                     `json:"files"`
}

type runtimeManifestAssembly struct {
	Path   string                         `json:"path"`
	Size   int64                          `json:"size"`
	SHA256 string                         `json:"sha256"`
	Parts  []string                       `json:"parts,omitempty"`
	Recipe string                         `json:"recipe,omitempty"`
	Inputs []runtimeManifestAssemblyInput `json:"inputs,omitempty"`
}

type runtimeManifestAssemblyInput struct {
	Role string `json:"role"`
	Path string `json:"path"`
}

type runtimeManifestFile struct {
	Path       string `json:"path"`
	RemotePath string `json:"remotePath,omitempty"`
	Size       int64  `json:"size"`
	SHA256     string `json:"sha256"`
}

func loadRuntimeModelManifest() (runtimeModelManifest, error) {
	var manifest runtimeModelManifest
	if err := json.Unmarshal(modelManifestJSON, &manifest); err != nil {
		return manifest, fmt.Errorf("decode model manifest: %w", err)
	}
	if manifest.Schema != modelManifestSchema || manifest.Integrity != "size-and-sha256" || len(manifest.Models) == 0 {
		return manifest, errors.New("model manifest metadata is invalid")
	}
	return manifest, nil
}

func modelSourcesDescriptor() (ModelSourcesDescriptor, error) {
	manifest, err := loadRuntimeModelManifest()
	if err != nil {
		return ModelSourcesDescriptor{}, err
	}
	result := ModelSourcesDescriptor{
		Policy:    "user-selected",
		Detection: "installation-ui",
		Integrity: manifest.Integrity,
		Cache:     "device-persistent",
	}
	for _, model := range manifest.Models {
		var size int64
		for _, file := range model.Files {
			size += file.Size
		}
		result.TotalSize += size
		result.Models = append(result.Models, RuntimeModelSourceDescriptor{
			Role:        model.Role,
			Name:        filepath.Base(model.Sources["huggingface"].Repository),
			Destination: model.Destination,
			FileCount:   len(model.Files),
			Size:        size,
			Providers:   model.Sources,
		})
	}
	return result, nil
}

func normalizeModelProvider(provider string) (string, error) {
	provider = strings.ToLower(strings.TrimSpace(provider))
	if provider == "" {
		provider = dsvDefaultModelProvider
	}
	if provider != "huggingface" && provider != "modelscope" {
		return "", errors.New("modelProvider must be huggingface or modelscope")
	}
	return provider, nil
}

func sourceModelArtifacts(provider string, ranks ...int) (map[string][]ArtifactFile, int64, error) {
	provider, err := normalizeModelProvider(provider)
	if err != nil {
		return nil, 0, err
	}
	manifest, err := loadRuntimeModelManifest()
	if err != nil {
		return nil, 0, err
	}
	artifacts := make(map[string][]ArtifactFile, len(manifest.Models))
	var total int64
	for _, model := range manifest.Models {
		if len(ranks) > 0 && len(model.Ranks) > 0 {
			allowed := false
			for _, rank := range model.Ranks {
				allowed = allowed || rank == ranks[0]
			}
			if !allowed {
				continue
			}
		}
		if model.Role == "" || model.Role == "." || model.Role == ".." || strings.ContainsAny(model.Role, "\x00\r\n\\:") || filepath.Base(model.Role) != model.Role {
			return nil, 0, fmt.Errorf("model manifest role %q is invalid", model.Role)
		}
		source, ok := model.Sources[provider]
		if !ok || strings.TrimSpace(source.Repository) == "" || len(source.Revision) != 40 {
			return nil, 0, fmt.Errorf("model manifest has no %s source for %s", provider, model.Role)
		}
		files := make([]ArtifactFile, 0, len(model.Files))
		for _, item := range model.Files {
			name := strings.TrimSpace(item.Path)
			if name == "" || name == "." || name == ".." || strings.ContainsAny(name, "\x00\r\n\\:") || filepath.Base(name) != name || item.Size <= 0 || !validSHA256(item.SHA256) {
				return nil, 0, fmt.Errorf("model manifest file %q is invalid", item.Path)
			}
			remotePath := item.RemotePath
			if remotePath == "" {
				remotePath = name
			}
			downloadURL, err := modelArtifactURL(provider, source.Repository, source.Revision, remotePath)
			if err != nil {
				return nil, 0, err
			}
			files = append(files, ArtifactFile{
				Name:   name,
				Size:   item.Size,
				SHA256: strings.ToLower(item.SHA256),
				URL:    downloadURL,
			})
			total += item.Size
		}
		artifacts[model.Role] = files
	}
	return artifacts, total, nil
}

func modelArtifacts(provider string, ranks ...int) (map[string][]ArtifactFile, int64, error) {
	sources, _, err := sourceModelArtifacts(provider, ranks...)
	if err != nil {
		return nil, 0, err
	}
	manifest, err := loadRuntimeModelManifest()
	if err != nil {
		return nil, 0, err
	}
	artifacts := map[string][]ArtifactFile{}
	var total int64
	for _, model := range manifest.Models {
		originals, exists := sources[model.Role]
		if !exists || model.StageOnly {
			continue
		}
		byName := map[string]ArtifactFile{}
		for _, file := range originals {
			byName[file.Name] = file
		}
		consumed := map[string]bool{}
		assembled := []ArtifactFile{}
		for _, definition := range model.Assemblies {
			if definition.Path == "" || definition.Path == "." || definition.Path == ".." || filepath.Base(definition.Path) != definition.Path || !validSHA256(definition.SHA256) || definition.Size <= 0 || (len(definition.Parts) == 0 && definition.Recipe == "") {
				return nil, 0, errors.New("invalid rank assembly metadata")
			}
			file := ArtifactFile{Name: definition.Path, Size: definition.Size, SHA256: strings.ToLower(definition.SHA256)}
			if definition.Recipe != "" {
				recipe, ok := byName[definition.Recipe]
				if !ok || !strings.HasSuffix(recipe.Name, ".json") || recipe.Size > 8<<20 || len(definition.Inputs) == 0 {
					return nil, 0, errors.New("invalid exact-byte rank recipe")
				}
				file.Recipe = model.Role + "/" + recipe.Name
				used := map[string]bool{}
				for _, input := range append(append([]runtimeManifestAssemblyInput{}, definition.Inputs...), runtimeManifestAssemblyInput{Role: model.Role, Path: recipe.Name}) {
					key := input.Role + "/" + input.Path
					if used[key] {
						continue
					}
					used[key] = true
					found := false
					for _, sourceFile := range sources[input.Role] {
						if sourceFile.Name == input.Path {
							sourceFile.SourceRole = input.Role
							file.Parts = append(file.Parts, sourceFile)
							found = true
							if input.Role == model.Role {
								consumed[input.Path] = true
							}
							break
						}
					}
					if !found {
						return nil, 0, fmt.Errorf("rank recipe %s references unknown source %s", definition.Recipe, key)
					}
				}
				assembled = append(assembled, file)
				continue
			}
			var size int64
			for _, name := range definition.Parts {
				part, ok := byName[name]
				if !ok || consumed[name] {
					return nil, 0, errors.New("rank assembly references missing or duplicate source parts")
				}
				consumed[name] = true
				file.Parts = append(file.Parts, part)
				size += part.Size
			}
			if size != file.Size {
				return nil, 0, errors.New("rank assembly size does not match its published parts")
			}
			assembled = append(assembled, file)
		}
		for _, file := range originals {
			if !consumed[file.Name] {
				assembled = append(assembled, file)
			}
		}
		artifacts[model.Role] = assembled
		for _, file := range assembled {
			total += file.Size
		}
	}
	return artifacts, total, nil
}

func downloadArtifacts(input map[string][]ArtifactFile) map[string][]ArtifactFile {
	result := map[string][]ArtifactFile{}
	seen := map[string]bool{}
	for role, files := range input {
		for _, file := range files {
			if len(file.Parts) > 0 {
				for _, part := range file.Parts {
					partRole := part.SourceRole
					if partRole == "" {
						partRole = role
					}
					key := partRole + "/" + part.Name
					if !seen[key] {
						result[partRole] = append(result[partRole], part)
						seen[key] = true
					}
				}
			} else {
				key := role + "/" + file.Name
				if !seen[key] {
					result[role] = append(result[role], file)
					seen[key] = true
				}
			}
		}
	}
	return result
}

func modelArtifactFileCount(artifacts map[string][]ArtifactFile) int {
	count := 0
	for _, files := range artifacts {
		count += len(files)
	}
	return count
}

func modelArtifactURL(provider string, repository string, revision string, name string) (string, error) {
	escape := func(value string) (string, error) {
		parts := strings.Split(strings.TrimSpace(value), "/")
		if len(parts) == 0 {
			return "", errors.New("model source path is empty")
		}
		for index, part := range parts {
			if part == "" || part == "." || part == ".." {
				return "", errors.New("model source path is invalid")
			}
			parts[index] = url.PathEscape(part)
		}
		return strings.Join(parts, "/"), nil
	}
	repository, err := escape(repository)
	if err != nil {
		return "", err
	}
	revision, err = escape(revision)
	if err != nil {
		return "", err
	}
	name, err = escape(name)
	if err != nil {
		return "", err
	}
	switch provider {
	case "huggingface":
		return "https://huggingface.co/" + repository + "/resolve/" + revision + "/" + name, nil
	case "modelscope":
		return "https://modelscope.cn/models/" + repository + "/resolve/" + revision + "/" + name, nil
	default:
		return "", errors.New("unsupported model provider")
	}
}
