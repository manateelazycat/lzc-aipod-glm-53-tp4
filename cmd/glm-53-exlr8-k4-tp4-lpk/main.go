package main

import (
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"

	"glm53-exlr8-k4-tp4-platform/internal/config"
	"glm53-exlr8-k4-tp4-platform/internal/lpk"
)

func main() {
	port := flag.Int("port", envInt("GLM53_K4_TP4_LPK_PORT", lpk.DefaultPort), "HTTP 端口")
	backendURL := flag.String("backend-url", os.Getenv("AIPOD_BACKEND_URL"), "AI Pod 主项目桥接地址")
	dataDir := flag.String("data-dir", os.Getenv("LZC_AGENT_DATA_DIR"), "部署记录保存目录")
	render := flag.Bool("render-compose", false, "输出实际四机部署使用的单节点 Compose")
	rank := flag.Int("node-rank", 0, "节点序号：0 主节点，1..3 工作节点")
	concurrency := flag.Int("concurrency", config.DefaultConcurrency, "最大并发数")
	contextLength := flag.Int("context-length", config.DefaultContextLength, "最大上下文长度")
	modelRoot := flag.String("model-root", "/var/lib/lzc-ai-agent/data/cloud.lazycat.aipod.glm-53-exlr8-k4-tp4/models", "包含 common、dflash2 和 rank0..3 的模型目录")
	provider := flag.String("model-provider", "modelscope", "模型来源")
	mgmtIP := flag.String("mgmt-ip", "", "主节点管理口 IPv4")
	fleetCtrlIPs := flag.String("fleet-ctrl-ips", "", "已验证四节点控制面光口 IPv4（逗号分隔）")
	driver := flag.String("driver-signature", "", "已验证驱动摘要")
	hardware := flag.String("hardware-signature", "", "已验证硬件摘要")
	flag.Parse()

	if *render {
		compose, err := lpk.RenderCompose(*rank, *concurrency, *contextLength, *modelRoot, *provider, *mgmtIP, *fleetCtrlIPs, *driver, *hardware)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Print(string(compose))
		return
	}

	server, err := lpk.NewServer(*backendURL, *dataDir)
	if err != nil {
		log.Fatal(err)
	}
	defer server.Close()

	httpServer := &http.Server{Addr: fmt.Sprintf(":%d", *port), Handler: server.Handler()}
	go func() {
		<-signalChan()
		_ = httpServer.Close()
	}()
	log.Printf("GLM 5.3 TP4 LPK listening on %s", httpServer.Addr)
	if err := httpServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatal(err)
	}
}

func envInt(name string, fallback int) int {
	if value := os.Getenv(name); value != "" {
		var parsed int
		if _, err := fmt.Sscanf(value, "%d", &parsed); err == nil && parsed > 0 {
			return parsed
		}
	}
	return fallback
}

func signalChan() <-chan os.Signal {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGINT, syscall.SIGTERM)
	return ch
}
