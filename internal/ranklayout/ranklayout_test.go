package ranklayout

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"testing"
)

func TestEngramAndDSWStreamingRoundTrip(t *testing.T) {
	dir := t.TempDir()
	for _, sub := range []string{"layout", "engram", "checkpoint", "rank1"} {
		if err := os.MkdirAll(filepath.Join(dir, sub), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	// 1. Test Engram streaming assembly (rank 1 of 4, 20 rows total -> rows [5, 10))
	totalRows := uint64(20)
	shardBuf := make([]byte, 64+totalRows*engramWeightBytes+totalRows*engramScaleBytes)
	wBase := uint64(64)
	sBase := wBase + totalRows*engramWeightBytes
	for r := uint64(0); r < totalRows; r++ {
		for b := uint64(0); b < engramWeightBytes; b++ {
			shardBuf[wBase+r*engramWeightBytes+b] = byte((r*13 + b*7) & 0xff)
		}
		for b := uint64(0); b < engramScaleBytes; b++ {
			shardBuf[sBase+r*engramScaleBytes+b] = byte((120 + r + b) & 0xff)
		}
	}
	engramShardPath := filepath.Join(dir, "engram/model-00047-of-00048.safetensors")
	if err := os.WriteFile(engramShardPath, shardBuf, 0o644); err != nil {
		t.Fatal(err)
	}

	// Expected engram output for rank 1 (lo=5, hi=10)
	lo, hi := uint64(5), uint64(10)
	wantEngram := make([]byte, engramHeaderBytes+(hi-lo)*engramRowBytes)
	binary.LittleEndian.PutUint64(wantEngram[0:8], engramMagic)
	binary.LittleEndian.PutUint64(wantEngram[8:16], 1)
	binary.LittleEndian.PutUint64(wantEngram[16:24], lo)
	binary.LittleEndian.PutUint64(wantEngram[24:32], hi)
	binary.LittleEndian.PutUint64(wantEngram[32:40], totalRows)
	binary.LittleEndian.PutUint64(wantEngram[40:48], engramRowBytes)
	for i := uint64(0); i < hi-lo; i++ {
		r := lo + i
		dst := engramHeaderBytes + i*engramRowBytes
		copy(wantEngram[dst:dst+engramWeightBytes], shardBuf[wBase+r*engramWeightBytes:wBase+(r+1)*engramWeightBytes])
		copy(wantEngram[dst+engramWeightBytes:dst+engramRowBytes], shardBuf[sBase+r*engramScaleBytes:sBase+(r+1)*engramScaleBytes])
	}
	wantEngramSHA := sha256.Sum256(wantEngram)
	wantEngramHex := hex.EncodeToString(wantEngramSHA[:])

	// 2. Test DSW streaming assembly with L1, L3 values, L3 scales, Cols, and RowsSeg
	// Build checkpoint shard with:
	// - "layers.0.attn.wo_b.weight": F8_E4M3 [16, 256], Cols cut -> rank 1 gets [16, 64], Layout L1
	// - "layers.0.ffn.experts.0.w1.weight" & "1.w1.weight": I8 [64, 32] (logical K=64), Rows cut -> rank 1 gets [16, 32], Layout L3 (E2M1X2)
	// - "layers.0.ffn.experts.0.w1.scale" & "1.w1.scale": F8_E8M0 [64, 2] (logical K=64), Rows cut -> rank 1 gets [16, 2], Layout L3 (F8_E8M0)
	wobSrc := make([]byte, 16*256)
	for i := range wobSrc {
		wobSrc[i] = byte((i*31 + 17) & 0xff)
	}
	exp0W := make([]byte, 64*32)
	exp1W := make([]byte, 64*32)
	exp0S := make([]byte, 64*2)
	exp1S := make([]byte, 64*2)
	for i := range exp0W {
		exp0W[i] = byte((i*11 + 3) & 0xff)
		exp1W[i] = byte((i*19 + 9) & 0xff)
	}
	for i := range exp0S {
		exp0S[i] = byte(115 + (i % 12))
		exp1S[i] = byte(118 + (i % 9))
	}

	var ckptBuf []byte
	addTensor := func(b []byte) uint64 {
		off := uint64(len(ckptBuf))
		ckptBuf = append(ckptBuf, b...)
		return off
	}
	offWob := addTensor(wobSrc)
	offE0W := addTensor(exp0W)
	offE1W := addTensor(exp1W)
	offE0S := addTensor(exp0S)
	offE1S := addTensor(exp1S)

	ckptPath := filepath.Join(dir, "checkpoint/model-00001-of-00048.safetensors")
	if err := os.WriteFile(ckptPath, ckptBuf, 0o644); err != nil {
		t.Fatal(err)
	}

	layout := SafetensorsLayout{
		Schema: "ds41f.tp4.safetensors-layout.v1",
		Shards: []ShardMeta{
			{Index: 0, Name: "model-00001-of-00048.safetensors", Role: "checkpoint", Size: int64(len(ckptBuf))},
			{Index: 1, Name: "model-00047-of-00048.safetensors", Role: "engram", Size: int64(len(shardBuf))},
		},
		Tensors: map[string]SourceTensorMeta{
			"layers.1.engram.embed.weight":       {Shard: 1, DType: "F8_E4M3", Shape: []uint64{totalRows, engramWeightBytes}, Offset: wBase, Bytes: totalRows * engramWeightBytes},
			"layers.1.engram.embed.scale":        {Shard: 1, DType: "F8_E8M0", Shape: []uint64{totalRows, engramScaleBytes}, Offset: sBase, Bytes: totalRows * engramScaleBytes},
			"layers.0.attn.wo_b.weight":          {Shard: 0, DType: "F8_E4M3", Shape: []uint64{16, 256}, Offset: offWob, Bytes: uint64(len(wobSrc))},
			"layers.0.ffn.experts.0.w1.weight":   {Shard: 0, DType: "I8", Shape: []uint64{64, 32}, Offset: offE0W, Bytes: uint64(len(exp0W))},
			"layers.0.ffn.experts.1.w1.weight":   {Shard: 0, DType: "I8", Shape: []uint64{64, 32}, Offset: offE1W, Bytes: uint64(len(exp1W))},
			"layers.0.ffn.experts.0.w1.scale":    {Shard: 0, DType: "F8_E8M0", Shape: []uint64{64, 2}, Offset: offE0S, Bytes: uint64(len(exp0S))},
			"layers.0.ffn.experts.1.w1.scale":    {Shard: 0, DType: "F8_E8M0", Shape: []uint64{64, 2}, Offset: offE1S, Bytes: uint64(len(exp1S))},
		},
	}
	rawLayout, _ := json.Marshal(layout)
	layoutPath := filepath.Join(dir, "layout/safetensors-layout.json")
	if err := os.WriteFile(layoutPath, rawLayout, 0o644); err != nil {
		t.Fatal(err)
	}

	// Verify Engram stream
	engramRecipe := Recipe{
		Schema:       "ds41f.tp4.engram-recipe.v1",
		Kind:         "engram",
		OutputName:   "engram-l1-r1of4.bin",
		Size:         int64(len(wantEngram)),
		SHA256:       wantEngramHex,
		Rank:         1,
		World:        4,
		LayoutFile:   "layout/safetensors-layout.json",
		Layer:        1,
		Rows:         totalRows,
		Lo:           lo,
		Hi:           hi,
		WeightTensor: "layers.1.engram.embed.weight",
		ScaleTensor:  "layers.1.engram.embed.scale",
	}
	rawEngramRec, _ := json.Marshal(engramRecipe)
	engramRecPath := filepath.Join(dir, "rank1/rank1-engram-l1-recipe.json")
	if err := os.WriteFile(engramRecPath, rawEngramRec, 0o644); err != nil {
		t.Fatal(err)
	}

	allowed := map[string]int64{
		"layout/safetensors-layout.json":               int64(len(rawLayout)),
		"engram/model-00047-of-00048.safetensors":      int64(len(shardBuf)),
		"checkpoint/model-00001-of-00048.safetensors":  int64(len(ckptBuf)),
		"rank1/rank1-engram-l1-recipe.json":            int64(len(rawEngramRec)),
	}
	rc, err := Open(dir, engramRecPath, "engram-l1-r1of4.bin", int64(len(wantEngram)), wantEngramHex, allowed)
	if err != nil {
		t.Fatalf("Open engram failed: %v", err)
	}
	gotEngram, err := io.ReadAll(rc)
	rc.Close()
	if err != nil {
		t.Fatalf("Read engram failed: %v", err)
	}
	if string(gotEngram) != string(wantEngram) {
		t.Fatalf("engram output bytes mismatch")
	}

	// Build expected DSW for rank 1
	wobSlice := make([]byte, 16*64)
	for r := 0; r < 16; r++ {
		copy(wobSlice[r*64:(r+1)*64], wobSrc[r*256+64:r*256+128])
	}
	wobTiled := make([]byte, 4096)
	l1Tile(wobSlice, wobTiled[:16*64], 16, 64)

	expWSlice := make([]byte, 2*16*32)
	copy(expWSlice[0:16*32], exp0W[16*32:32*32])
	copy(expWSlice[16*32:32*32], exp1W[16*32:32*32])
	expWTiled := make([]byte, 4096)
	l3MatrixValues(expWSlice[0:16*32], expWTiled[0:16*32], 16, 64)
	l3MatrixValues(expWSlice[16*32:32*32], expWTiled[16*32:32*32], 16, 64)

	expSSlice := make([]byte, 2*16*2)
	copy(expSSlice[0:16*2], exp0S[16*2:32*2])
	copy(expSSlice[16*2:32*2], exp1S[16*2:32*2])
	expSTiled := make([]byte, 4096)
	l3MatrixScales(expSSlice[0:16*2], expSTiled[0:16*2], 16, 64)
	l3MatrixScales(expSSlice[16*2:32*2], expSTiled[16*2:32*2], 16, 64)

	// Header + 3 TOC entries (dataOffset = 8192)
	hdrAndToc := make([]byte, 8192)
	copy(hdrAndToc[0:8], "DSGB10W1")
	binary.LittleEndian.PutUint32(hdrAndToc[8:12], 2)
	binary.LittleEndian.PutUint32(hdrAndToc[12:16], 4096)
	binary.LittleEndian.PutUint32(hdrAndToc[16:20], 1) // rank 1
	binary.LittleEndian.PutUint32(hdrAndToc[20:24], 4) // world 4
	binary.LittleEndian.PutUint32(hdrAndToc[24:28], 3) // 3 tensors
	binary.LittleEndian.PutUint32(hdrAndToc[28:32], 512)
	binary.LittleEndian.PutUint64(hdrAndToc[32:40], 4096)
	binary.LittleEndian.PutUint64(hdrAndToc[40:48], 8192)
	binary.LittleEndian.PutUint64(hdrAndToc[48:56], 3*4096)
	binary.LittleEndian.PutUint64(hdrAndToc[56:64], 8192+3*4096)
	binary.LittleEndian.PutUint32(hdrAndToc[64:68], 4096)

	putTOC := func(idx int, name, source string, dtype, ndim uint32, shape [4]uint64, off, bytes uint64, kind, nstack, layoutID, crc uint32) {
		b := hdrAndToc[4096+idx*512 : 4096+(idx+1)*512]
		copy(b[0:128], name)
		copy(b[128:256], source)
		binary.LittleEndian.PutUint32(b[352:356], dtype)
		binary.LittleEndian.PutUint32(b[356:360], ndim)
		for d := 0; d < 4; d++ {
			binary.LittleEndian.PutUint64(b[360+d*8:368+d*8], shape[d])
		}
		binary.LittleEndian.PutUint64(b[392:400], off)
		binary.LittleEndian.PutUint64(b[400:408], bytes)
		binary.LittleEndian.PutUint32(b[408:412], kind)
		binary.LittleEndian.PutUint32(b[412:416], nstack)
		binary.LittleEndian.PutUint32(b[420:424], crc)
		binary.LittleEndian.PutUint32(b[428:432], layoutID)
	}
	putTOC(0, "layers.0.attn.wo_b.weight", "layers.0.attn.wo_b.weight", 3, 2, [4]uint64{16, 64}, 8192, 16*64, 3, 0, 1, crc32.Checksum(wobTiled[:16*64], castagnoliTable))
	putTOC(1, "layers.0.ffn.experts.w1.weight", "layers.0.ffn.experts.{e}.w1.weight", 5, 3, [4]uint64{2, 16, 32}, 8192+4096, 2*16*32, 2, 2, 3, crc32.Checksum(expWTiled[:2*16*32], castagnoliTable))
	putTOC(2, "layers.0.ffn.experts.w1.scale", "layers.0.ffn.experts.{e}.w1.scale", 4, 3, [4]uint64{2, 16, 2}, 8192+8192, 2*16*2, 2, 2, 3, crc32.Checksum(expSTiled[:2*16*2], castagnoliTable))
	binary.LittleEndian.PutUint32(hdrAndToc[68:72], crc32.Checksum(hdrAndToc[4096:4096+3*512], castagnoliTable))

	hdrPath := filepath.Join(dir, "rank1/rank1-header.bin")
	if err := os.WriteFile(hdrPath, hdrAndToc, 0o644); err != nil {
		t.Fatal(err)
	}

	var wantDSW []byte
	wantDSW = append(wantDSW, hdrAndToc...)
	wantDSW = append(wantDSW, wobTiled...)
	wantDSW = append(wantDSW, expWTiled...)
	wantDSW = append(wantDSW, expSTiled...)
	wantDSWSHA := sha256.Sum256(wantDSW)
	wantDSWHex := hex.EncodeToString(wantDSWSHA[:])

	dswRec := Recipe{
		Schema:     "ds41f.tp4.dsw-recipe.v1",
		Kind:       "dsw",
		OutputName: "rank1.dsw",
		Size:       int64(len(wantDSW)),
		SHA256:     wantDSWHex,
		Rank:       1,
		World:      4,
		HeaderFile: "rank1/rank1-header.bin",
		LayoutFile: "layout/safetensors-layout.json",
	}
	rawDSWRec, _ := json.Marshal(dswRec)
	dswRecPath := filepath.Join(dir, "rank1/rank1-dsw-recipe.json")
	if err := os.WriteFile(dswRecPath, rawDSWRec, 0o644); err != nil {
		t.Fatal(err)
	}
	allowed["rank1/rank1-header.bin"] = int64(len(hdrAndToc))
	allowed["rank1/rank1-dsw-recipe.json"] = int64(len(rawDSWRec))

	dswRC, err := Open(dir, dswRecPath, "rank1.dsw", int64(len(wantDSW)), wantDSWHex, allowed)
	if err != nil {
		t.Fatalf("Open dsw failed: %v", err)
	}
	gotDSW, err := io.ReadAll(dswRC)
	dswRC.Close()
	if err != nil {
		t.Fatalf("Read dsw failed: %v", err)
	}
	if string(gotDSW) != string(wantDSW) {
		t.Fatalf("DSW output bytes mismatch")
	}
}
