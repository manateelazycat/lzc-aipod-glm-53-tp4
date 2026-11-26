package lpk

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"
)

func makeFourTestDevices() []Device {
	return []Device{
		{SerialNumber: "1421826028433", Name: "01 孤城", Model: "T5000", IP: "192.168.1.124", Online: true},
		{SerialNumber: "1421826028434", Name: "02 残月", Model: "T5000", IP: "192.168.1.104", Online: true},
		{SerialNumber: "1421826028250", Name: "03 寒星", Model: "T5000", IP: "192.168.1.160", Online: true},
		{SerialNumber: "1421826028139", Name: "04 长风", Model: "T5000", IP: "192.168.1.134", Online: true},
	}
}

func makeSwitchedSnapshots(addrs [4][4][]string) [4]opticalSnapshot {
	devices := makeFourTestDevices()
	var snaps [4]opticalSnapshot
	macFor := func(rank, rail int) string {
		return fmt.Sprintf("3c:6d:66:c1:%02x:%02x", rank+1, rail+1)
	}
	for r := 0; r < 4; r++ {
		ifaces := []opticalInterface{
			{Name: "enP2p1s0", MAC: fmt.Sprintf("3c:6d:66:00:00:%02x", r+1), MTU: 1500, Up: true, Carrier: true, Addresses: []string{devices[r].IP + "/24"}},
		}
		for rail := 0; rail < 4; rail++ {
			ifaces = append(ifaces, opticalInterface{
				Name:      canonicalOpticalRails[rail],
				MAC:       macFor(r, rail),
				MTU:       8966,
				Up:        true,
				Carrier:   true,
				Addresses: addrs[r][rail],
			})
		}
		peers := []opticalPeer{}
		for rail := 0; rail < 4; rail++ {
			for q := 0; q < 4; q++ {
				if q == r {
					continue
				}
				// Simulate flat L2 optical switch where all 16 ports are in one broadcast domain!
				for qRail := 0; qRail < 4; qRail++ {
					peers = append(peers, opticalPeer{
						Interface:     canonicalOpticalRails[rail],
						PeerRank:      q,
						PeerSerial:    devices[q].SerialNumber,
						PeerInterface: canonicalOpticalRails[qRail],
						PeerMAC:       macFor(q, qRail),
						PeerPort:      30600,
					})
				}
			}
		}
		snaps[r] = opticalSnapshot{
			OK:         true,
			Serial:     devices[r].SerialNumber,
			Rank:       r,
			Interfaces: ifaces,
			Routes:     []opticalRoute{{Network: "0.0.0.0/0", Interface: "enP2p1s0"}},
			Peers:      peers,
			TMRReady:   true,
		}
	}
	return snaps
}

func TestPlanOpticalNetworkExtendsExisting24OverMismatched30(t *testing.T) {
	// Real cluster Problem 2 reproduction:
	// Ranks 0 & 1 (.124 & .104) have 192.168.100..103.{1,2}/24
	// Ranks 2 & 3 (.160 & .134) have incompatible 10.160.0..3.{1,2}/30!
	var addrs [4][4][]string
	for rail := 0; rail < 4; rail++ {
		addrs[0][rail] = []string{fmt.Sprintf("192.168.%d.1/24", 100+rail)}
		addrs[1][rail] = []string{fmt.Sprintf("192.168.%d.2/24", 100+rail)}
		addrs[2][rail] = []string{fmt.Sprintf("10.160.%d.1/30", rail)}
		addrs[3][rail] = []string{fmt.Sprintf("10.160.%d.2/30", rail)}
	}
	snaps := makeSwitchedSnapshots(addrs)
	plans, err := planOpticalNetwork(snaps, makeFourTestDevices())
	if err != nil {
		t.Fatalf("planOpticalNetwork failed: %v", err)
	}
	for rail := 0; rail < 4; rail++ {
		want := [4]string{
			fmt.Sprintf("192.168.%d.1/24", 100+rail),
			fmt.Sprintf("192.168.%d.2/24", 100+rail),
			fmt.Sprintf("192.168.%d.3/24", 100+rail),
			fmt.Sprintf("192.168.%d.4/24", 100+rail),
		}
		for r := 0; r < 4; r++ {
			if plans[r][rail].LocalCIDR != want[r] {
				t.Fatalf("rank %d rail %d got %s, want %s", r, rail, plans[r][rail].LocalCIDR, want[r])
			}
			if len(plans[r][rail].Peers) != 3 {
				t.Fatalf("rank %d rail %d peers = %d, want 3", r, rail, len(plans[r][rail].Peers))
			}
		}
	}
}

func TestPlanOpticalNetworkAllocatesClean24WhenOnly30OrEmpty(t *testing.T) {
	var addrs [4][4][]string
	for rail := 0; rail < 4; rail++ {
		addrs[2][rail] = []string{fmt.Sprintf("10.160.%d.1/30", rail)}
		addrs[3][rail] = []string{fmt.Sprintf("10.160.%d.2/30", rail)}
	}
	snaps := makeSwitchedSnapshots(addrs)
	plans, err := planOpticalNetwork(snaps, makeFourTestDevices())
	if err != nil {
		t.Fatalf("planOpticalNetwork failed: %v", err)
	}
	for rail := 0; rail < 4; rail++ {
		for r := 0; r < 4; r++ {
			if !strings.HasSuffix(plans[r][rail].LocalCIDR, "/24") {
				t.Fatalf("expected /24 allocation, got %s", plans[r][rail].LocalCIDR)
			}
		}
	}
}

func TestLivePrepareOpticalNetwork4(t *testing.T) {
	backend := strings.TrimSpace(os.Getenv("TP4_LIVE_BACKEND_URL"))
	if backend == "" {
		t.Skip("TP4_LIVE_BACKEND_URL not set")
	}
	srv, err := NewServer(backend, t.TempDir())
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()

	devices := makeFourTestDevices()
	netResult, err := srv.prepareOpticalNetwork(context.Background(), devices, "andy", func(msg string) {
		t.Logf("[optical-progress] %s", msg)
	})
	if err != nil {
		t.Fatalf("prepareOpticalNetwork failed: %v", err)
	}
	encoded, _ := json.MarshalIndent(netResult, "", "  ")
	t.Logf("LIVE 4-NODE OPTICAL AUTO-REPAIR SUCCEEDED:\n%s", string(encoded))
	if !netResult.TMRReady || netResult.Rails != 4 {
		t.Fatalf("expected TMRReady=true and Rails=4, got %+v", netResult)
	}
}

