package lpk

import "fmt"

// Resolve the union of files actually missing on selected devices against the
// fixed source manifest. Unknown status details never become download paths.
func missingModelArtifacts(provider string, statuses ...ArtifactStatus) (map[string][]ArtifactFile, int64, error) {
	return missingModelArtifactsForRanks(provider, nil, statuses...)
}

func missingModelArtifactsForRanks(provider string, ranks []int, statuses ...ArtifactStatus) (map[string][]ArtifactFile, int64, error) {
	all, total, err := modelArtifacts(provider, ranks...)
	if err != nil {
		return nil, 0, err
	}
	if len(statuses) == 0 {
		return all, total, nil
	}
	known := make(map[string]bool)
	for role, files := range all {
		for _, file := range files {
			known[role+"/"+file.Name] = true
		}
	}
	wanted := make(map[string]bool)
	full := false
	for _, status := range statuses {
		if status.Ready {
			continue
		}
		if len(status.Missing) == 0 {
			full = true
		}
		for _, name := range status.Missing {
			if !known[name] {
				return nil, 0, fmt.Errorf("主项目返回了未知的模型缺失文件 %q", name)
			}
			wanted[name] = true
		}
	}
	if full {
		return all, total, nil
	}
	result := make(map[string][]ArtifactFile)
	var bytes int64
	for role, files := range all {
		for _, file := range files {
			if wanted[role+"/"+file.Name] {
				result[role] = append(result[role], file)
				bytes += file.Size
			}
		}
	}
	return result, bytes, nil
}
