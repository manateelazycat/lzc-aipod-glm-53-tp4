package lpk

import (
	"encoding/hex"
	"errors"
	"strings"
)

func runtimeImageForProvider(provider string) (RuntimeImageDescriptor, error) {
	image := runtimeImageDescriptor()
	if len(image.Sources) == 0 {
		return image, errors.New("runtime archive requires both pinned model-hub sources")
	}
	provider, err := normalizeModelProvider(provider)
	if err != nil {
		return image, err
	}
	image.URL, err = runtimeArchiveSourceURL(provider, image.Sources[provider], image.Name)
	if err != nil {
		return image, err
	}
	return image, validateRuntimeImageDescriptor(image)
}

func runtimeArchiveSourceURL(provider string, source RuntimeModelProviderDescriptor, name string) (string, error) {
	if len(source.Revision) != 40 || !strings.HasPrefix(source.Repository, "manateelazycat/") {
		return "", errors.New("runtime mirror must use a pinned owner's repository")
	}
	if _, err := hex.DecodeString(source.Revision); err != nil {
		return "", errors.New("runtime mirror revision is invalid")
	}
	remotePath := strings.TrimSpace(source.Path)
	if remotePath == "" {
		remotePath = name
	}
	return modelArtifactURL(provider, source.Repository, source.Revision, remotePath)
}

func validateRuntimeArchiveURL(image RuntimeImageDescriptor) error {
	if image.CDNURL != "" {
		return errors.New("Registry CDN is forbidden for new runtime releases")
	}
	matched := false
	for _, provider := range []string{"huggingface", "modelscope"} {
		want, err := runtimeArchiveSourceURL(provider, image.Sources[provider], image.Name)
		if err != nil {
			return err
		}
		matched = matched || image.URL == want
	}
	if !matched {
		return errors.New("runtime image URL must match one of its two pinned model-hub sources")
	}
	return nil
}

func runtimeArchiveRepository(image RuntimeImageDescriptor) string {
	for _, provider := range []string{"huggingface", "modelscope"} {
		source := image.Sources[provider]
		if want, err := runtimeArchiveSourceURL(provider, source, image.Name); err == nil && want == image.URL {
			return source.Repository
		}
	}
	return ""
}
