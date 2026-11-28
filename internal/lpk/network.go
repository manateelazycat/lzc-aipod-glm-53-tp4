package lpk

import (
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	_ "embed"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/netip"
	"net/url"
	"strconv"
	"strings"
	"time"

	"glm53-exlr8-k4-tp4-platform/internal/config"
)

//go:embed network_helper.py
var networkHelper []byte

const (
	networkTimeout   = 180 * time.Second
	opticalTargetMTU = 8966
)

var errOpticalDiscoveryPending = errors.New("四机光口交换拓扑尚未稳定")

type opticalDiscoveryTiming struct {
	minimum, timeout, stable, poll time.Duration
}

var opticalDiscoveryWait = opticalDiscoveryTiming{3 * time.Second, 25 * time.Second, time.Second, 300 * time.Millisecond}

type opticalInterface struct {
	Name      string   `json:"name"`
	MAC       string   `json:"mac"`
	MTU       int      `json:"mtu"`
	Up        bool     `json:"up"`
	Carrier   bool     `json:"carrier"`
	Addresses []string `json:"addresses"`
}

type opticalRoute struct {
	Network   string `json:"network"`
	Interface string `json:"interface"`
	Metric    int    `json:"metric,omitempty"`
	MTU       int    `json:"mtu,omitempty"`
}

type opticalPeer struct {
	Interface     string `json:"interface"`
	PeerRank      int    `json:"peerRank"`
	PeerSerial    string `json:"peerSerial"`
	PeerInterface string `json:"peerInterface"`
	PeerMAC       string `json:"peerMac"`
	PeerPort      int    `json:"peerPort"`
}

type opticalPlanPeer struct {
	PeerRank int    `json:"peerRank"`
	PeerIP   string `json:"peerIP"`
	PeerPort int    `json:"peerPort"`
}

type opticalPlan struct {
	Interface   string            `json:"interface"`
	LocalCIDR   string            `json:"localCIDR"`
	MTU         int               `json:"mtu"`
	Peers       []opticalPlanPeer `json:"peers"`
	TCPVerified bool              `json:"tcpVerified,omitempty"`
}

type opticalSnapshot struct {
	OK                bool               `json:"ok"`
	Error             string             `json:"error"`
	Serial            string             `json:"serial"`
	Rank              int                `json:"rank"`
	Interfaces        []opticalInterface `json:"interfaces"`
	Routes            []opticalRoute     `json:"routes"`
	Peers             []opticalPeer      `json:"peers"`
	Verified          []opticalPlan      `json:"verified"`
	Plan              []opticalPlan      `json:"plan"`
	DiscoveryErrors   map[string]string  `json:"discoveryErrors"`
	DriverSignature   string             `json:"driverSignature"`
	HardwareSignature string             `json:"hardwareSignature"`
	TMRReady          bool               `json:"tmrReady"`
}

type opticalNetwork struct {
	RailIPs            [4][4]string `json:"railIPs"`
	FleetCtrlIPs       [4]string    `json:"fleetCtrlIPs"`
	ManagementIP       string       `json:"managementIP"`
	Rails              int          `json:"rails"`
	DriverSignatures   [4]string    `json:"driverSignatures"`
	HardwareSignatures [4]string    `json:"hardwareSignatures"`
	TMRReady           bool         `json:"tmrReady"`
}

var canonicalOpticalRails = [4]string{"mgbe0_0", "mgbe1_0", "mgbe2_0", "mgbe3_0"}

func opticalName(name string) bool {
	return name == "mgbe0_0" || name == "mgbe1_0" || name == "mgbe2_0" || name == "mgbe3_0"
}

func opticalLinks(snapshot opticalSnapshot, managementIP string) map[string]opticalInterface {
	excluded := map[string]bool{}
	for _, route := range snapshot.Routes {
		if route.Network == "0.0.0.0/0" {
			excluded[route.Interface] = true
		}
	}
	for _, link := range snapshot.Interfaces {
		for _, cidr := range link.Addresses {
			if prefix, err := netip.ParsePrefix(cidr); err == nil && prefix.Addr().String() == managementIP {
				excluded[link.Name] = true
			}
		}
	}
	result := map[string]opticalInterface{}
	for _, link := range snapshot.Interfaces {
		if opticalName(link.Name) && !excluded[link.Name] {
			result[link.Name] = link
		}
	}
	return result
}

func prefixesOverlap(a, b netip.Prefix) bool {
	return a.Contains(b.Addr()) || b.Contains(a.Addr())
}

// A subnet is usable for 4-node TP4 switched communication only if it is RFC1918
// IPv4 with prefix <= /29 (at least 6 host addresses) and not network/broadcast.
func usableFourNodeOpticalAddress(prefix netip.Prefix) bool {
	a := prefix.Addr()
	if !a.Is4() || !a.IsPrivate() || prefix.Bits() < 8 || prefix.Bits() > 29 {
		return false
	}
	masked := prefix.Masked().Addr().As4()
	end := masked
	for bit := prefix.Bits(); bit < 32; bit++ {
		end[bit/8] |= byte(1 << (7 - bit%8))
	}
	return a != prefix.Masked().Addr() && a != netip.AddrFrom4(end)
}

func opticalSubnetFree4(prefix netip.Prefix, snapshots [4]opticalSnapshot, railIface string) bool {
	for rank := 0; rank < 4; rank++ {
		for _, link := range snapshots[rank].Interfaces {
			if link.Name == railIface {
				continue
			}
			for _, cidr := range link.Addresses {
				other, err := netip.ParsePrefix(cidr)
				if err == nil && prefixesOverlap(prefix, other.Masked()) {
					return false
				}
			}
		}
		for _, route := range snapshots[rank].Routes {
			other, err := netip.ParsePrefix(route.Network)
			if err == nil && other.Bits() > 0 && other.Bits() < 32 && route.Interface != railIface && prefixesOverlap(prefix, other.Masked()) {
				return false
			}
		}
	}
	return true
}

func allocateRemainingHostsInSubnet(subnet netip.Prefix, assigned *[4]netip.Prefix) bool {
	taken := map[netip.Addr]bool{}
	for r := 0; r < 4; r++ {
		if assigned[r].IsValid() {
			if taken[assigned[r].Addr()] {
				return false
			}
			taken[assigned[r].Addr()] = true
		}
	}
	cursor := subnet.Masked().Addr().Next()
	for r := 0; r < 4; r++ {
		if assigned[r].IsValid() {
			continue
		}
		for subnet.Contains(cursor) {
			candidate := netip.PrefixFrom(cursor, subnet.Bits())
			cursor = cursor.Next()
			if usableFourNodeOpticalAddress(candidate) && !taken[candidate.Addr()] {
				assigned[r] = candidate
				taken[candidate.Addr()] = true
				break
			}
		}
		if !assigned[r].IsValid() {
			return false
		}
	}
	return true
}

// Plan 4-node switched IPv4 subnets across mgbe0_0..3_0 from authenticated L2
// reachability. Automatically repairs missing IPv4s and /30 subnet mismatches
// by converging all 4 ranks onto a unified conflict-free /24 per rail.
func planOpticalNetwork(snapshots [4]opticalSnapshot, devices []Device) ([4][]opticalPlan, error) {
	var plans [4][]opticalPlan
	if len(devices) != 4 {
		return plans, errors.New("四机光口检查必须提供 4 台设备信息")
	}

	var links [4]map[string]opticalInterface
	seenMACs := map[string]string{}
	for rank := 0; rank < 4; rank++ {
		links[rank] = opticalLinks(snapshots[rank], devices[rank].IP)
		if len(links[rank]) != 4 {
			return plans, fmt.Errorf("第 %d 台算力舱缺少 4 个可用的非管理光口", rank+1)
		}
		for _, railName := range canonicalOpticalRails {
			link, ok := links[rank][railName]
			if !ok || !link.Up || !link.Carrier {
				return plans, fmt.Errorf("%w: 第 %d 台光口 %s 尚未就绪 (up=%v carrier=%v)", errOpticalDiscoveryPending, rank+1, railName, link.Up, link.Carrier)
			}
			macKey := strings.ToLower(link.MAC)
			owner := fmt.Sprintf("rank%d:%s", rank, railName)
			if prev, dup := seenMACs[macKey]; dup {
				return plans, fmt.Errorf("检测到重复的光口 MAC 地址 %s (%s 与 %s)", link.MAC, prev, owner)
			}
			seenMACs[macKey] = owner
		}
	}

	usedSubnets := []netip.Prefix{}
	subnetAvailable := func(prefix netip.Prefix, railName string) bool {
		if !opticalSubnetFree4(prefix, snapshots, railName) {
			return false
		}
		for _, u := range usedSubnets {
			if prefixesOverlap(prefix, u) {
				return false
			}
		}
		return true
	}

	clusterSeedInput := fmt.Sprintf("%s\n%s\n%s\n%s",
		devices[0].SerialNumber, devices[1].SerialNumber, devices[2].SerialNumber, devices[3].SerialNumber)
	clusterHash := sha256.Sum256([]byte(clusterSeedInput))

	for railIdx, railName := range canonicalOpticalRails {
		// Verify complete K_4 authenticated L2 reachability on this rail across all 4 nodes.
		var peerPorts [4][4]int
		for r := 0; r < 4; r++ {
			for q := 0; q < 4; q++ {
				if r == q {
					continue
				}
				found := 0
				var sighting opticalPeer
				for _, p := range snapshots[r].Peers {
					if p.Interface == railName && p.PeerRank == q && p.PeerInterface == railName {
						found++
						sighting = p
					}
				}
				if found != 1 {
					return plans, fmt.Errorf("%w: 光口 %s 在节点 %d → 节点 %d 上的二层发现尚未完成", errOpticalDiscoveryPending, railName, r+1, q+1)
				}
				if !strings.EqualFold(sighting.PeerMAC, links[q][railName].MAC) {
					return plans, fmt.Errorf("%w: 光口 %s 节点 %d 记录的节点 %d MAC 已变化，等待收敛", errOpticalDiscoveryPending, railName, r+1, q+1)
				}
				peerPorts[r][q] = sighting.PeerPort
			}
		}

		// Try reusing an existing conflict-free >=4-host subnet already present on one or more nodes
		// (preferring subnets shared by the most nodes, e.g. preserving .124/.104's /24 and extending to .160/.134).
		var candidateSubnets []netip.Prefix
		subnetSeen := map[netip.Prefix]bool{}
		for r := 0; r < 4; r++ {
			for _, cidr := range links[r][railName].Addresses {
				p, err := netip.ParsePrefix(cidr)
				if err != nil || !usableFourNodeOpticalAddress(p) {
					continue
				}
				masked := p.Masked()
				if !subnetSeen[masked] && subnetAvailable(masked, railName) {
					subnetSeen[masked] = true
					candidateSubnets = append(candidateSubnets, masked)
				}
			}
		}

		var chosen [4]netip.Prefix
		bestExistingCount := -1
		for _, sub := range candidateSubnets {
			var attempt [4]netip.Prefix
			taken := map[netip.Addr]bool{}
			existingCount := 0
			conflict := false
			for r := 0; r < 4; r++ {
				for _, cidr := range links[r][railName].Addresses {
					p, err := netip.ParsePrefix(cidr)
					if err == nil && usableFourNodeOpticalAddress(p) && p.Masked() == sub {
						if taken[p.Addr()] {
							conflict = true
							break
						}
						attempt[r] = p
						taken[p.Addr()] = true
						existingCount++
						break
					}
				}
				if conflict {
					break
				}
			}
			if conflict || !allocateRemainingHostsInSubnet(sub, &attempt) {
				continue
			}
			if existingCount > bestExistingCount {
				bestExistingCount = existingCount
				chosen = attempt
				if existingCount == 4 {
					break
				}
			}
		}

		// If no existing subnet can accommodate all 4 nodes (e.g. only /30 or empty),
		// deterministically allocate a clean conflict-free /24 subnet.
		if !chosen[0].IsValid() {
			for offset := 0; offset < 4096; offset++ {
				third := byte((int(clusterHash[railIdx]) + railIdx*17 + offset) % 256)
				base := [4]byte{10, byte(204 + (offset/256)%32), third, 0}
				if offset >= 1024 {
					base = [4]byte{172, byte(20 + ((offset-1024)/256)%12), third, 0}
				}
				sub := netip.PrefixFrom(netip.AddrFrom4(base), 24)
				if subnetAvailable(sub, railName) {
					for r := 0; r < 4; r++ {
						ipBytes := base
						ipBytes[3] = byte(r + 1)
						chosen[r] = netip.PrefixFrom(netip.AddrFrom4(ipBytes), 24)
					}
					break
				}
			}
		}
		if !chosen[0].IsValid() {
			return plans, fmt.Errorf("找不到与四台设备现有网络均不冲突的光口 %s /24 网段", railName)
		}
		usedSubnets = append(usedSubnets, chosen[0].Masked())

		mtu := 9000
		for r := 0; r < 4; r++ {
			if links[r][railName].MTU < mtu {
				mtu = links[r][railName].MTU
			}
		}
		if mtu < 1500 {
			return plans, fmt.Errorf("%w: 光口 %s MTU 低于 1500 (%d)", errOpticalDiscoveryPending, railName, mtu)
		}

		for r := 0; r < 4; r++ {
			peers := make([]opticalPlanPeer, 0, 3)
			for q := 0; q < 4; q++ {
				if q == r {
					continue
				}
				peers = append(peers, opticalPlanPeer{
					PeerRank: q,
					PeerIP:   chosen[q].Addr().String(),
					PeerPort: peerPorts[r][q],
				})
			}
			plans[r] = append(plans[r], opticalPlan{
				Interface: railName,
				LocalCIDR: chosen[r].String(),
				MTU:       mtu,
				Peers:     peers,
			})
		}
	}

	return plans, validateFourNodeOpticalPlans(plans)
}

func validateFourNodeOpticalPlans(plans [4][]opticalPlan) error {
	for r := 0; r < 4; r++ {
		if len(plans[r]) != 4 {
			return errors.New("TP=4 需要全部四台算力舱的四路光口均互通")
		}
	}
	seenSubnets := map[netip.Prefix]bool{}
	for railIdx := 0; railIdx < 4; railIdx++ {
		p0, err := netip.ParsePrefix(plans[0][railIdx].LocalCIDR)
		if err != nil {
			return err
		}
		sub := p0.Masked()
		if seenSubnets[sub] {
			return errors.New("四路光口必须使用四个独立的 /24 子网")
		}
		seenSubnets[sub] = true
		seenIPs := map[netip.Addr]bool{p0.Addr(): true}
		for r := 1; r < 4; r++ {
			pr, rErr := netip.ParsePrefix(plans[r][railIdx].LocalCIDR)
			if rErr != nil || pr.Masked() != sub || seenIPs[pr.Addr()] {
				return errors.New("同一光口平面上的四台设备必须共享同一子网且拥有唯一 IPv4")
			}
			seenIPs[pr.Addr()] = true
		}
	}
	return nil
}

func waitOpticalDiscovery(ctx context.Context, devices []Device,
	action func(int, map[string]any) (opticalSnapshot, error), timing opticalDiscoveryTiming) ([4]opticalSnapshot, [4][]opticalPlan, error) {
	var snapshots [4]opticalSnapshot
	var plans [4][]opticalPlan
	started := time.Now()
	var stableSince time.Time
	var lastKey string
	for {
		for rank := 0; rank < 4; rank++ {
			if err := ctx.Err(); err != nil {
				return snapshots, plans, err
			}
			var err error
			req := map[string]any{"action": "snapshot"}
			var peerMACs []string
			for other := range snapshots {
				if other == rank {
					continue
				}
				for _, link := range snapshots[other].Interfaces {
					if opticalName(link.Name) && link.MAC != "" {
						peerMACs = append(peerMACs, link.MAC)
					}
				}
			}
			if len(peerMACs) > 0 {
				req["peerMacs"] = peerMACs
			}
			snapshots[rank], err = action(rank, req)
			if err != nil {
				return snapshots, plans, err
			}
			for _, name := range canonicalOpticalRails {
				if detail := snapshots[rank].DiscoveryErrors[name]; detail != "" {
					return snapshots, plans, fmt.Errorf("第 %d 台光口 %s 发现失败: %s", rank+1, name, detail)
				}
			}
		}
		var err error
		plans, err = planOpticalNetwork(snapshots, devices)
		now := time.Now()
		if err != nil {
			if !errors.Is(err, errOpticalDiscoveryPending) {
				return snapshots, plans, err
			}
			stableSince = time.Time{}
			lastKey = ""
		} else {
			var macs [4][]string
			for rank := 0; rank < 4; rank++ {
				links := opticalLinks(snapshots[rank], devices[rank].IP)
				for _, row := range plans[rank] {
					macs[rank] = append(macs[rank], links[row.Interface].MAC)
				}
			}
			encoded, _ := json.Marshal(struct {
				Plans [4][]opticalPlan
				MACs  [4][]string
			}{plans, macs})
			key := string(encoded)
			if stableSince.IsZero() || key != lastKey {
				stableSince, lastKey = now, key
			}
			if now.Sub(started) >= timing.minimum && now.Sub(stableSince) >= timing.stable {
				return snapshots, plans, nil
			}
		}
		if now.Sub(started) >= timing.timeout {
			if err != nil {
				return snapshots, plans, err
			}
			return snapshots, plans, errors.New("四机光口配对或 MAC 持续变化，未在期限内稳定")
		}
		select {
		case <-ctx.Done():
			return snapshots, plans, ctx.Err()
		case <-time.After(timing.poll):
		}
	}
}

func networkActionPath(secret string, action any) string {
	body, _ := json.Marshal(action)
	encoded := base64.RawURLEncoding.EncodeToString(body)
	stamp := strconv.FormatInt(time.Now().Unix(), 10)
	mac := hmac.New(sha256.New, []byte(secret))
	mac.Write([]byte(stamp + ":" + encoded))
	return "/action/" + encoded + "?time=" + stamp + "&sig=" + hex.EncodeToString(mac.Sum(nil))
}

func networkCompose(rank int, devices []Device, job, clusterID, secret string, port int) string {
	serials := make([]string, len(devices))
	for i, d := range devices {
		serials[i] = d.SerialNumber
	}
	device := devices[rank]
	settings, _ := json.Marshal(map[string]any{
		"serial":                    device.SerialNumber,
		"rank":                      rank,
		"clusterSerials":            serials,
		"managementIP":              device.IP,
		"job":                       job,
		"cluster":                   clusterID,
		"secret":                    secret,
		"port":                      port,
		"lifetime":                  240,
		"sharedLockDir":             "/shared-optical-lock",
		"compatLockDirs":            []string{"/legacy-glm-lock", "/legacy-deepseek-lock", "/legacy-vision-lock"},
		"fecDir":                    "/host-fec",
		"napiDir":                   "/host-napi",
		"udevDir":                   "/udev",
		"sysctlDir":                 "/sysctl",
		"ipv4ConfDir":               "/host-ipv4-conf",
		"modulesDir":                "/host-modules",
		"tmrDevPath":                "/host-dev/mgbe_zc",
		"tmrInitstatePath":          "/sys/module/lzc_mgbe_zc/initstate",
		"driverSignatureRequired":   true,
		"hardwareSignatureRequired": true,
		"hardwareModelFile":         "/host-hardware-model",
	})
	entrypoint, _ := json.Marshal([]string{
		"python3", "-c",
		"import base64;exec(compile(base64.b64decode('" + base64.StdEncoding.EncodeToString(networkHelper) + "'),'glm-53-exlr8-k4-tp4-network','exec'))",
	})
	return fmt.Sprintf(`services:
  network:
    image: %s
    pull_policy: never
    entrypoint: %s
    network_mode: host
    runtime: runc
    restart: "no"
    cap_drop: [ALL]
    cap_add: [NET_ADMIN, NET_RAW, DAC_OVERRIDE, SYS_MODULE]
    device_cgroup_rules:
      - "c *:* rwm"
    environment:
      NVIDIA_VISIBLE_DEVICES: "void"
      GLM53_K4_TP4_NETWORK_CONFIG: %s
    volumes:
      - /var/lib/lzc-ai-agent/glm-53-exlr8-k4-tp4-network:/state
      - /var/lib/lzc-ai-agent/optical-network-shared:/shared-optical-lock
      - /var/lib/lzc-ai-agent/glm53f-network:/legacy-glm-lock
      - /var/lib/lzc-ai-agent/deepseek41-network:/legacy-deepseek-lock
      - /var/lib/lzc-ai-agent/deepseek-v4-network:/legacy-vision-lock
      - /etc/netplan:/netplan
      - /etc/NetworkManager/conf.d:/nm-conf
      - /etc/NetworkManager/system-connections:/nm-connections
      - /etc/sysctl.d:/sysctl
      - /etc/udev/rules.d:/udev
      - /proc/sys/net/ipv4/conf:/host-ipv4-conf
      - /proc/device-tree/model:/host-hardware-model:ro
      - /dev:/host-dev
      - /lib/modules:/host-modules:ro
      - /sys/class/net/mgbe0_0/device/nvethernet/pcs_baser_fec:/host-fec/mgbe0_0
      - /sys/class/net/mgbe1_0/device/nvethernet/pcs_baser_fec:/host-fec/mgbe1_0
      - /sys/class/net/mgbe2_0/device/nvethernet/pcs_baser_fec:/host-fec/mgbe2_0
      - /sys/class/net/mgbe3_0/device/nvethernet/pcs_baser_fec:/host-fec/mgbe3_0
      - /sys/class/net/mgbe0_0/threaded:/host-napi/mgbe0_0
      - /sys/class/net/mgbe1_0/threaded:/host-napi/mgbe1_0
      - /sys/class/net/mgbe2_0/threaded:/host-napi/mgbe2_0
      - /sys/class/net/mgbe3_0/threaded:/host-napi/mgbe3_0
    healthcheck:
      test: [CMD, python3, -c, %s]
      interval: 1s
      timeout: 3s
      retries: 10
      start_period: 2s
`, config.RuntimeImage, entrypoint, strconv.Quote(string(settings)),
		strconv.Quote(fmt.Sprintf("import urllib.request;urllib.request.urlopen('http://127.0.0.1:%d/health',timeout=2).read()", port)))
}

func (s *Server) opticalAction(ctx context.Context, device Device, userID string, port int, secret string, action any) (opticalSnapshot, error) {
	var result HealthResponse
	err := s.postHostJSON(ctx, "/devices/"+url.PathEscape(device.SerialNumber)+"/services/health", HealthRequest{Port: port, Path: networkActionPath(secret, action)}, userID, &result)
	var snapshot opticalSnapshot
	if err != nil {
		return snapshot, err
	}
	if !result.Healthy {
		return snapshot, fmt.Errorf("光口检查组件不可用: %s", result.Error)
	}
	if err := json.Unmarshal([]byte(result.Body), &snapshot); err != nil {
		return snapshot, err
	}
	if !snapshot.OK {
		return snapshot, errors.New(snapshot.Error)
	}
	if snapshot.Serial != device.SerialNumber {
		return snapshot, errors.New("光口检查组件的设备身份不匹配")
	}
	return snapshot, nil
}

func (s *Server) cleanupOpticalNetwork(devices []Device, started []int, completed bool, userID string, port int, secret, serviceID string) error {
	var result error
	for _, rank := range started {
		if !completed {
			rollback, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			_, rollbackErr := s.opticalAction(rollback, devices[rank], userID, port, secret, map[string]any{"action": "rollback"})
			cancel()
			if rollbackErr != nil {
				result = errors.Join(result, fmt.Errorf("第 %d 台光口回滚未确认（组件退出时会重试）: %w", rank+1, rollbackErr))
			}
		}
		cleanup, cancel := context.WithTimeout(context.Background(), processStopTimeout)
		stopErr := s.postHostJSONWithClient(cleanup, s.stopClient, "/devices/"+url.PathEscape(devices[rank].SerialNumber)+"/process/stop", ProcessStopRequest{PackageIDs: []string{serviceID}}, userID, nil)
		cancel()
		if stopErr != nil {
			result = errors.Join(result, fmt.Errorf("关闭第 %d 台光口检查组件失败: %w", rank+1, stopErr))
		}
	}
	return result
}

// prepareOpticalNetwork executes the 4-node switched optical auto-repair transaction:
// 1. Deploys short-lived authenticated helpers on all 4 nodes.
// 2. Automatically heals Problem 1 (NO-CARRIER BASE-R FEC mismatch, MTU 8966, and lzc_mgbe_zc reinit).
// 3. Discovers 4-node K_4 switched topology over signed 0x88B7 Ethernet frames.
// 4. Automatically heals Problem 2 (unifies /24 IPv4 subnets, cleans stale low-MTU /32 routes, sets ARP flux sysctls).
// 5. Verifies jumbo DF UDP + 64 KiB TCP echo + TMR readiness across all 48 directed paths, then persists.
func (s *Server) prepareOpticalNetwork(ctx context.Context, devices []Device, userID string, progress func(string)) (network opticalNetwork, err error) {
	ctx, cancel := context.WithTimeout(ctx, networkTimeout)
	defer cancel()
	if len(devices) != config.RequiredDeviceCount {
		return network, fmt.Errorf("TP=4 光口检查需要 %d 台设备", config.RequiredDeviceCount)
	}
	seed := make([]byte, 32)
	if _, err = rand.Read(seed); err != nil {
		return network, err
	}
	secret := hex.EncodeToString(seed)
	job := hex.EncodeToString(seed[:8])
	clusterHash := sha256.Sum256([]byte(fmt.Sprintf("%s\n%s\n%s\n%s",
		devices[0].SerialNumber, devices[1].SerialNumber, devices[2].SerialNumber, devices[3].SerialNumber)))
	clusterID := hex.EncodeToString(clusterHash[:6])
	serviceID := "glm-53-exlr8-k4-tp4-net-" + job
	port := 30500 + int(seed[8])*8 + int(seed[9])%8

	started := []int{}
	completed := false
	defer func() {
		err = errors.Join(err, s.cleanupOpticalNetwork(devices, started, completed, userID, port, secret, serviceID))
	}()

	if progress != nil {
		progress("启动四机光口与 TMR 零拷贝驱动自检修复组件")
	}
	for rank := range devices {
		started = append(started, rank)
		request := DeployServiceRequest{
			ServiceID:    serviceID,
			Compose:      networkCompose(rank, devices, job, clusterID, secret, port),
			DirOverWrite: true,
			ExtraEnv:     map[string]string{},
		}
		if err = s.postHostJSONWithClient(ctx, s.deploymentClient, "/devices/"+url.PathEscape(devices[rank].SerialNumber)+"/services/deploy", request, userID, nil); err != nil {
			return network, fmt.Errorf("第 %d 台光口检查组件启动失败: %w", rank+1, err)
		}
	}

	if progress != nil {
		progress("检查并自动修复四机光口物理载波 (BASE-R FEC)、巨帧 MTU 与 TMR 驱动")
	}
	for rank := range devices {
		if _, err = s.opticalAction(ctx, devices[rank], userID, port, secret, map[string]any{"action": "heal_links"}); err != nil {
			return network, fmt.Errorf("第 %d 台光口链路与 TMR 自动修复失败: %w", rank+1, err)
		}
	}
	for rank := range devices {
		if _, err = s.opticalAction(ctx, devices[rank], userID, port, secret, map[string]any{"action": "reset_discovery"}); err != nil {
			return network, err
		}
	}

	if progress != nil {
		progress("发现四机光交换二层拓扑并规划无冲突 /24 光口子网")
	}
	snapshots, plans, err := waitOpticalDiscovery(ctx, devices, func(rank int, action map[string]any) (opticalSnapshot, error) {
		return s.opticalAction(ctx, devices[rank], userID, port, secret, action)
	}, opticalDiscoveryWait)
	if err != nil {
		return network, err
	}
	if err = validateFourNodeOpticalPlans(plans); err != nil {
		return network, err
	}

	for rank := 0; rank < 4; rank++ {
		if !validSHA256(snapshots[rank].DriverSignature) || !validSHA256(snapshots[rank].HardwareSignature) {
			return network, fmt.Errorf("第 %d 台算力舱驱动或硬件身份缺失", rank+1)
		}
		if !snapshots[rank].TMRReady {
			return network, fmt.Errorf("第 %d 台算力舱 TMR 零拷贝驱动 (/dev/mgbe_zc) 未就绪", rank+1)
		}
		network.DriverSignatures[rank] = snapshots[rank].DriverSignature
		network.HardwareSignatures[rank] = snapshots[rank].HardwareSignature
	}

	for rank := range devices {
		if _, err = s.opticalAction(ctx, devices[rank], userID, port, secret, map[string]any{"action": "apply", "plan": plans[rank]}); err != nil {
			return network, fmt.Errorf("第 %d 台光口 IPv4 子网与路由自动修复失败: %w", rank+1, err)
		}
	}

	if progress != nil {
		progress("验证四机四平面双向巨帧、TCP 握手与 TMR 零拷贝状态")
	}
	for rank := range devices {
		for index := range plans[rank] {
			snapshots[rank], err = s.opticalAction(ctx, devices[rank], userID, port, secret, map[string]any{"action": "verify", "index": index})
			if err != nil {
				return network, fmt.Errorf("第 %d 台光口 %s 通信验证失败: %w", rank+1, plans[rank][index].Interface, err)
			}
		}
		if len(snapshots[rank].Verified) != 4 {
			return network, fmt.Errorf("第 %d 台光口通信验证结果不完整", rank+1)
		}
		for index, row := range snapshots[rank].Verified {
			if !row.TCPVerified || row.Interface != plans[rank][index].Interface || row.LocalCIDR != plans[rank][index].LocalCIDR {
				return network, fmt.Errorf("第 %d 台光口通信验证结果与规划不一致", rank+1)
			}
		}
		if !snapshots[rank].TMRReady {
			return network, fmt.Errorf("第 %d 台算力舱验证后 TMR 状态异常", rank+1)
		}
	}

	for rank := range devices {
		if _, err = s.opticalAction(ctx, devices[rank], userID, port, secret, map[string]any{"action": "persist"}); err != nil {
			return network, fmt.Errorf("第 %d 台光口配置持久化失败: %w", rank+1, err)
		}
	}
	for rank := range devices {
		if _, err = s.opticalAction(ctx, devices[rank], userID, port, secret, map[string]any{"action": "finish"}); err != nil {
			return network, err
		}
	}
	completed = true

	for rank := 0; rank < 4; rank++ {
		for rail := 0; rail < 4; rail++ {
			ip := strings.Split(plans[rank][rail].LocalCIDR, "/")[0]
			network.RailIPs[rank][rail] = ip
		}
		network.FleetCtrlIPs[rank] = network.RailIPs[rank][0]
	}
	network.Rails = 4
	network.ManagementIP = devices[0].IP
	network.TMRReady = true

	if progress != nil {
		progress(fmt.Sprintf("四机光口与 TMR 零拷贝网络已就绪：控制面 %s", strings.Join(network.FleetCtrlIPs[:], ", ")))
	}
	return network, nil
}
