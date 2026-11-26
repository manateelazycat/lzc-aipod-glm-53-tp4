package ranklayout

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	dswHeaderBytes    = 4096
	dswTocEntryBytes  = 512
	dswAlign          = 4096
	engramMagic       = uint64(0x31344E4531565344) // "DSV41EN1"
	engramHeaderBytes = 4096
	engramWeightBytes = 256
	engramScaleBytes  = 8
	engramRowBytes    = 264
	engramChunkRows   = 65536
)

var castagnoliTable = crc32.MakeTable(crc32.Castagnoli)

type Recipe struct {
	Schema       string `json:"schema"`
	Kind         string `json:"kind"` // "dsw" or "engram"
	OutputName   string `json:"outputName"`
	Size         int64  `json:"size"`
	SHA256       string `json:"sha256"`
	Rank         int    `json:"rank"`
	World        int    `json:"world"`
	HeaderFile   string `json:"headerFile,omitempty"`
	LayoutFile   string `json:"layoutFile"`
	Layer        int    `json:"layer,omitempty"`
	Rows         uint64 `json:"rows,omitempty"`
	Lo           uint64 `json:"lo,omitempty"`
	Hi           uint64 `json:"hi,omitempty"`
	WeightTensor string `json:"weightTensor,omitempty"`
	ScaleTensor  string `json:"scaleTensor,omitempty"`
}

type SafetensorsLayout struct {
	Schema  string                      `json:"schema"`
	Shards  []ShardMeta                 `json:"shards"`
	Tensors map[string]SourceTensorMeta `json:"tensors"`
}

type ShardMeta struct {
	Index  int    `json:"index"`
	Name   string `json:"name"`
	Role   string `json:"role"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

type SourceTensorMeta struct {
	Shard  int      `json:"shard"`
	DType  string   `json:"dtype"`
	Shape  []uint64 `json:"shape"`
	Offset uint64   `json:"offset"`
	Bytes  uint64   `json:"bytes"`
}

type tocEntry struct {
	Name     string
	Source   string
	DType    uint32
	NDim     uint32
	Shape    [4]uint64
	Offset   uint64
	Bytes    uint64
	Kind     uint32
	NStack   uint32
	NSeg     uint32
	CRC32C   uint32
	SrcNDim  uint32
	Layout   uint32
	SrcShape [4]uint64
}

func alignUp(x uint64) uint64 {
	return (x + dswAlign - 1) / dswAlign * dswAlign
}

func stDTypeBytes(dt string) (uint64, error) {
	switch dt {
	case "F32":
		return 4, nil
	case "BF16", "F16":
		return 2, nil
	case "F8_E4M3", "F8_E8M0", "I8", "U8":
		return 1, nil
	default:
		return 0, fmt.Errorf("unsupported safetensors dtype %q", dt)
	}
}

func cString(b []byte) string {
	for i, v := range b {
		if v == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}

func safeOpenAllowed(baseDir, rel string, allowed map[string]int64) (*os.File, int64, error) {
	cleanRel := filepath.Clean(strings.TrimSpace(rel))
	if cleanRel == "" || cleanRel == "." || strings.HasPrefix(cleanRel, "..") || filepath.IsAbs(cleanRel) {
		return nil, 0, fmt.Errorf("invalid relative artifact path %q", rel)
	}
	wantSize, ok := allowed[cleanRel]
	if !ok {
		return nil, 0, fmt.Errorf("artifact %q is not in the verified manifest inputs", cleanRel)
	}
	full := filepath.Join(baseDir, cleanRel)
	f, err := os.Open(full)
	if err != nil {
		return nil, 0, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, 0, err
	}
	if !st.Mode().IsRegular() || st.Size() != wantSize {
		f.Close()
		return nil, 0, fmt.Errorf("verified input %q size mismatch (got %d, want %d)", cleanRel, st.Size(), wantSize)
	}
	return f, wantSize, nil
}

func Open(baseDir, recipePath, outputName string, expectedSize int64, expectedSHA256 string, allowed map[string]int64) (io.ReadCloser, error) {
	baseClean := filepath.Clean(baseDir)
	relRecipe, err := filepath.Rel(baseClean, filepath.Clean(recipePath))
	if err != nil {
		return nil, err
	}
	rf, _, err := safeOpenAllowed(baseClean, relRecipe, allowed)
	if err != nil {
		return nil, err
	}
	rawRecipe, err := io.ReadAll(io.LimitReader(rf, 8<<20))
	rf.Close()
	if err != nil {
		return nil, err
	}
	var rec Recipe
	if err := json.Unmarshal(rawRecipe, &rec); err != nil {
		return nil, fmt.Errorf("decode rank recipe: %w", err)
	}
	if rec.OutputName != outputName || rec.Size != expectedSize || !strings.EqualFold(rec.SHA256, expectedSHA256) {
		return nil, errors.New("rank recipe identity does not match manifest target")
	}

	lf, _, err := safeOpenAllowed(baseClean, rec.LayoutFile, allowed)
	if err != nil {
		return nil, err
	}
	rawLayout, err := io.ReadAll(io.LimitReader(lf, 64<<20))
	lf.Close()
	if err != nil {
		return nil, err
	}
	var layout SafetensorsLayout
	if err := json.Unmarshal(rawLayout, &layout); err != nil {
		return nil, fmt.Errorf("decode safetensors layout: %w", err)
	}

	switch rec.Kind {
	case "engram":
		return openEngramStream(baseClean, rec, layout, allowed)
	case "dsw":
		return openDSWStream(baseClean, rec, layout, allowed)
	default:
		return nil, fmt.Errorf("unsupported rank recipe kind %q", rec.Kind)
	}
}

type engramStream struct {
	rec     Recipe
	wFile   *os.File
	sFile   *os.File
	wBase   uint64
	sBase   uint64
	curRow  uint64
	buf     []byte
	bufPos  int
	emitted int64
	hasher  hash.Hash
	wScratch []byte
	sScratch []byte
}

func openEngramStream(baseDir string, rec Recipe, layout SafetensorsLayout, allowed map[string]int64) (io.ReadCloser, error) {
	wt, okW := layout.Tensors[rec.WeightTensor]
	st, okS := layout.Tensors[rec.ScaleTensor]
	if !okW || !okS {
		return nil, errors.New("engram tensors missing from safetensors layout")
	}
	if rec.Hi <= rec.Lo || rec.Hi > rec.Rows || int64(engramHeaderBytes+(rec.Hi-rec.Lo)*engramRowBytes) != rec.Size {
		return nil, errors.New("invalid engram row bounds")
	}
	if wt.Shard < 0 || wt.Shard >= len(layout.Shards) || st.Shard < 0 || st.Shard >= len(layout.Shards) {
		return nil, errors.New("invalid engram shard index")
	}
	wMeta := layout.Shards[wt.Shard]
	sMeta := layout.Shards[st.Shard]
	wFile, _, err := safeOpenAllowed(baseDir, wMeta.Role+"/"+wMeta.Name, allowed)
	if err != nil {
		return nil, err
	}
	var sFile *os.File
	if st.Shard == wt.Shard {
		sFile = wFile
	} else {
		sFile, _, err = safeOpenAllowed(baseDir, sMeta.Role+"/"+sMeta.Name, allowed)
		if err != nil {
			wFile.Close()
			return nil, err
		}
	}

	hdr := make([]byte, engramHeaderBytes)
	binary.LittleEndian.PutUint64(hdr[0:8], engramMagic)
	binary.LittleEndian.PutUint64(hdr[8:16], uint64(rec.Layer))
	binary.LittleEndian.PutUint64(hdr[16:24], rec.Lo)
	binary.LittleEndian.PutUint64(hdr[24:32], rec.Hi)
	binary.LittleEndian.PutUint64(hdr[32:40], rec.Rows)
	binary.LittleEndian.PutUint64(hdr[40:48], engramRowBytes)

	h := sha256.New()
	h.Write(hdr)
	return &engramStream{
		rec:      rec,
		wFile:    wFile,
		sFile:    sFile,
		wBase:    wt.Offset,
		sBase:    st.Offset,
		curRow:   rec.Lo,
		buf:      hdr,
		bufPos:   0,
		emitted:  int64(len(hdr)),
		hasher:   h,
		wScratch: make([]byte, engramChunkRows*engramWeightBytes),
		sScratch: make([]byte, engramChunkRows*engramScaleBytes),
	}, nil
}

func (s *engramStream) Read(p []byte) (int, error) {
	if s.bufPos >= len(s.buf) {
		if s.curRow >= s.rec.Hi {
			if s.emitted != s.rec.Size {
				return 0, errors.New("engram stream ended with unexpected byte count")
			}
			got := hex.EncodeToString(s.hasher.Sum(nil))
			if !strings.EqualFold(got, s.rec.SHA256) {
				return 0, fmt.Errorf("engram stream SHA256 mismatch: got %s, want %s", got, s.rec.SHA256)
			}
			return 0, io.EOF
		}
		nRows := s.rec.Hi - s.curRow
		if nRows > engramChunkRows {
			nRows = engramChunkRows
		}
		wBytes := int(nRows * engramWeightBytes)
		sBytes := int(nRows * engramScaleBytes)
		if _, err := io.ReadFull(io.NewSectionReader(s.wFile, int64(s.wBase+s.curRow*engramWeightBytes), int64(wBytes)), s.wScratch[:wBytes]); err != nil {
			return 0, fmt.Errorf("read engram weights: %w", err)
		}
		if _, err := io.ReadFull(io.NewSectionReader(s.sFile, int64(s.sBase+s.curRow*engramScaleBytes), int64(sBytes)), s.sScratch[:sBytes]); err != nil {
			return 0, fmt.Errorf("read engram scales: %w", err)
		}
		outLen := int(nRows * engramRowBytes)
		if cap(s.buf) < outLen {
			s.buf = make([]byte, outLen)
		} else {
			s.buf = s.buf[:outLen]
		}
		for i := uint64(0); i < nRows; i++ {
			dstOff := int(i * engramRowBytes)
			wOff := int(i * engramWeightBytes)
			sOff := int(i * engramScaleBytes)
			copy(s.buf[dstOff:dstOff+engramWeightBytes], s.wScratch[wOff:wOff+engramWeightBytes])
			copy(s.buf[dstOff+engramWeightBytes:dstOff+engramRowBytes], s.sScratch[sOff:sOff+engramScaleBytes])
		}
		s.bufPos = 0
		s.curRow += nRows
		s.emitted += int64(outLen)
		s.hasher.Write(s.buf)
	}
	n := copy(p, s.buf[s.bufPos:])
	s.bufPos += n
	return n, nil
}

func (s *engramStream) Close() error {
	var firstErr error
	if s.sFile != nil && s.sFile != s.wFile {
		if err := s.sFile.Close(); err != nil {
			firstErr = err
		}
	}
	if s.wFile != nil {
		if err := s.wFile.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	s.wFile, s.sFile = nil, nil
	return firstErr
}

type dswStream struct {
	baseDir  string
	rec      Recipe
	layout   SafetensorsLayout
	allowed  map[string]int64
	entries  []tocEntry
	curIndex int
	shards   map[int]*os.File
	buf      []byte
	bufPos   int
	emitted  int64
	hasher   hash.Hash
}

func parseDSWHeaderAndTOC(raw []byte, wantRank, wantWorld int, wantFileBytes uint64) ([]tocEntry, error) {
	if len(raw) < dswHeaderBytes || string(raw[:8]) != "DSGB10W1" {
		return nil, errors.New("invalid DSW header magic")
	}
	version := binary.LittleEndian.Uint32(raw[8:12])
	hdrBytes := binary.LittleEndian.Uint32(raw[12:16])
	rank := binary.LittleEndian.Uint32(raw[16:20])
	world := binary.LittleEndian.Uint32(raw[20:24])
	nTensors := binary.LittleEndian.Uint32(raw[24:28])
	tocEntryBytes := binary.LittleEndian.Uint32(raw[28:32])
	tocOffset := binary.LittleEndian.Uint64(raw[32:40])
	dataOffset := binary.LittleEndian.Uint64(raw[40:48])
	fileBytes := binary.LittleEndian.Uint64(raw[56:64])
	tocCRC := binary.LittleEndian.Uint32(raw[68:72])
	if version != 2 || hdrBytes != dswHeaderBytes || int(rank) != wantRank || int(world) != wantWorld || tocEntryBytes != dswTocEntryBytes {
		return nil, errors.New("DSW header parameters mismatch")
	}
	if uint64(len(raw)) != dataOffset || fileBytes != wantFileBytes {
		return nil, errors.New("DSW header offsets mismatch")
	}
	tocBytes := uint64(nTensors) * dswTocEntryBytes
	if tocOffset != dswHeaderBytes || tocOffset+tocBytes > dataOffset {
		return nil, errors.New("DSW TOC bounds invalid")
	}
	tocSlice := raw[tocOffset : tocOffset+tocBytes]
	if crc32.Checksum(tocSlice, castagnoliTable) != tocCRC {
		return nil, errors.New("DSW TOC CRC32C mismatch")
	}
	entries := make([]tocEntry, nTensors)
	expectedOff := dataOffset
	for i := uint32(0); i < nTensors; i++ {
		b := tocSlice[i*dswTocEntryBytes : (i+1)*dswTocEntryBytes]
		var e tocEntry
		e.Name = cString(b[0:128])
		e.Source = cString(b[128:256])
		e.DType = binary.LittleEndian.Uint32(b[352:356])
		e.NDim = binary.LittleEndian.Uint32(b[356:360])
		for d := 0; d < 4; d++ {
			e.Shape[d] = binary.LittleEndian.Uint64(b[360+d*8 : 368+d*8])
		}
		e.Offset = binary.LittleEndian.Uint64(b[392:400])
		e.Bytes = binary.LittleEndian.Uint64(b[400:408])
		e.Kind = binary.LittleEndian.Uint32(b[408:412])
		e.NStack = binary.LittleEndian.Uint32(b[412:416])
		e.NSeg = binary.LittleEndian.Uint32(b[416:420])
		e.CRC32C = binary.LittleEndian.Uint32(b[420:424])
		e.SrcNDim = binary.LittleEndian.Uint32(b[424:428])
		e.Layout = binary.LittleEndian.Uint32(b[428:432])
		for d := 0; d < 4; d++ {
			e.SrcShape[d] = binary.LittleEndian.Uint64(b[432+d*8 : 440+d*8])
		}
		if e.Offset != expectedOff || e.Bytes == 0 {
			return nil, fmt.Errorf("DSW tensor %q offset mismatch at %d", e.Name, i)
		}
		expectedOff += alignUp(e.Bytes)
		entries[i] = e
	}
	if expectedOff != fileBytes {
		return nil, errors.New("DSW tensor end offset does not match file_bytes")
	}
	return entries, nil
}

func openDSWStream(baseDir string, rec Recipe, layout SafetensorsLayout, allowed map[string]int64) (io.ReadCloser, error) {
	hf, _, err := safeOpenAllowed(baseDir, rec.HeaderFile, allowed)
	if err != nil {
		return nil, err
	}
	rawHdr, err := io.ReadAll(io.LimitReader(hf, 16<<20))
	hf.Close()
	if err != nil {
		return nil, err
	}
	entries, err := parseDSWHeaderAndTOC(rawHdr, rec.Rank, rec.World, uint64(rec.Size))
	if err != nil {
		return nil, err
	}
	h := sha256.New()
	h.Write(rawHdr)
	return &dswStream{
		baseDir: baseDir,
		rec:     rec,
		layout:  layout,
		allowed: allowed,
		entries: entries,
		shards:  make(map[int]*os.File),
		buf:     rawHdr,
		bufPos:  0,
		emitted: int64(len(rawHdr)),
		hasher:  h,
	}, nil
}

func (s *dswStream) shardFile(idx int) (*os.File, error) {
	if f, ok := s.shards[idx]; ok {
		return f, nil
	}
	if idx < 0 || idx >= len(s.layout.Shards) {
		return nil, fmt.Errorf("shard index %d out of range", idx)
	}
	meta := s.layout.Shards[idx]
	f, _, err := safeOpenAllowed(s.baseDir, meta.Role+"/"+meta.Name, s.allowed)
	if err != nil {
		return nil, err
	}
	s.shards[idx] = f
	return f, nil
}

func (s *dswStream) readSourceSlice(src SourceTensorMeta, rank, world int, kind, nseg uint32, dst []byte) error {
	eb, err := stDTypeBytes(src.DType)
	if err != nil {
		return err
	}
	rows := uint64(1)
	if len(src.Shape) > 0 {
		rows = src.Shape[0]
	}
	rowBytes := eb
	for i := 1; i < len(src.Shape); i++ {
		rowBytes *= src.Shape[i]
	}
	f, err := s.shardFile(src.Shard)
	if err != nil {
		return err
	}

	readContig := func(row0, nrows uint64, out []byte) error {
		off := int64(src.Offset + row0*rowBytes)
		_, rerr := io.ReadFull(io.NewSectionReader(f, off, int64(nrows*rowBytes)), out)
		return rerr
	}

	switch kind {
	case 1: // Replicated
		return readContig(0, rows, dst)
	case 2: // Rows
		n := rows / uint64(world)
		return readContig(n*uint64(rank), n, dst)
	case 3: // Cols
		if len(src.Shape) != 2 {
			return errors.New("Cols cut requires 2D tensor")
		}
		nc := src.Shape[1] / uint64(world)
		col0 := nc * eb * uint64(rank)
		ncols := nc * eb
		if col0 == 0 && ncols == rowBytes {
			return readContig(0, rows, dst)
		}
		// Read in 16 MiB spans and extract column slices
		rowsPer := uint64(16<<20) / rowBytes
		if rowsPer < 1 {
			rowsPer = 1
		}
		spanBuf := make([]byte, rowsPer*rowBytes)
		for r := uint64(0); r < rows; r += rowsPer {
			cnt := rows - r
			if cnt > rowsPer {
				cnt = rowsPer
			}
			chunk := spanBuf[:cnt*rowBytes]
			if err := readContig(r, cnt, chunk); err != nil {
				return err
			}
			for i := uint64(0); i < cnt; i++ {
				srcRow := chunk[i*rowBytes+col0 : i*rowBytes+col0+ncols]
				copy(dst[(r+i)*ncols:(r+i+1)*ncols], srcRow)
			}
		}
		return nil
	case 4: // RowsSeg
		if nseg == 0 {
			return errors.New("RowsSeg with zero segments")
		}
		seg := rows / uint64(nseg)
		n := seg / uint64(world)
		segBytes := n * rowBytes
		for segIdx := uint64(0); segIdx < uint64(nseg); segIdx++ {
			if err := readContig(segIdx*seg+n*uint64(rank), n, dst[segIdx*segBytes:(segIdx+1)*segBytes]); err != nil {
				return err
			}
		}
		return nil
	default:
		return fmt.Errorf("unknown DSW slice kind %d", kind)
	}
}

func l1Tile(nat, til []byte, N, K uint64) {
	kTiles := K / 64
	for n := uint64(0); n < N; n++ {
		nTile := (n / 8) * kTiles
		nRem := (n % 8) * 64
		srcRow := n * K
		for k := uint64(0); k < K; k += 64 {
			dstOff := (nTile+(k/64))*512 + nRem
			copy(til[dstOff:dstOff+64], nat[srcRow+k:srcRow+k+64])
		}
	}
}

func l3MatrixValues(nat, til []byte, N, K uint64) {
	P := K / 64
	rb := K / 2
	for n := uint64(0); n < N; n++ {
		n16 := n / 16
		h := (n % 16) / 8
		g := n % 8
		srcRow := n * rb
		for p := uint64(0); p < P; p++ {
			baseP := (n16*P + p) * 32
			for l := uint64(0); l < 2; l++ {
				j4 := 4 * (2*h + l)
				srcPL := srcRow + 32*p + 16*l
				for t := uint64(0); t < 4; t++ {
					dstOff := (baseP + 4*g + t)*16 + j4
					srcOff := srcPL + 4*t
					copy(til[dstOff:dstOff+4], nat[srcOff:srcOff+4])
				}
			}
		}
	}
}

func l3MatrixScales(nat, til []byte, N, K uint64) {
	P := K / 64
	rb := K / 32
	for n := uint64(0); n < N; n++ {
		n16 := n / 16
		h := (n % 16) / 8
		g := n % 8
		srcRow := n * rb
		for p := uint64(0); p < P; p++ {
			baseG := ((n16*P + p)*8 + g) * 4
			for l := uint64(0); l < 2; l++ {
				til[baseG+2*h+l] = nat[srcRow+2*p+l]
			}
		}
	}
}

func (s *dswStream) buildNextTensor() error {
	e := s.entries[s.curIndex]
	s.curIndex++
	padded := alignUp(e.Bytes)
	nat := make([]byte, e.Bytes)

	if e.NStack == 0 {
		src, ok := s.layout.Tensors[e.Source]
		if !ok {
			return fmt.Errorf("missing source tensor %q", e.Source)
		}
		if err := s.readSourceSlice(src, s.rec.Rank, s.rec.World, e.Kind, e.NSeg, nat); err != nil {
			return fmt.Errorf("read tensor %q: %w", e.Name, err)
		}
	} else {
		per := e.Bytes / uint64(e.NStack)
		for exp := uint32(0); exp < e.NStack; exp++ {
			name := strings.Replace(e.Source, "{e}", strconv.FormatUint(uint64(exp), 10), 1)
			src, ok := s.layout.Tensors[name]
			if !ok {
				return fmt.Errorf("missing expert tensor %q", name)
			}
			dst := nat[uint64(exp)*per : uint64(exp+1)*per]
			if err := s.readSourceSlice(src, s.rec.Rank, s.rec.World, e.Kind, e.NSeg, dst); err != nil {
				return fmt.Errorf("read expert tensor %q: %w", name, err)
			}
		}
	}

	var out []byte
	if e.Layout == 0 {
		out = make([]byte, padded)
		copy(out, nat)
	} else {
		out = make([]byte, padded)
		switch e.Layout {
		case 1: // L1: F8_E4M3 [N][K]
			l1Tile(nat, out[:e.Bytes], e.Shape[0], e.Shape[1])
		case 2: // L2: BF16 [N][K] -> bytes [N][2K]
			l1Tile(nat, out[:e.Bytes], e.Shape[0], 2*e.Shape[1])
		case 3: // L3: stacked MXFP4
			lead := uint64(1)
			for i := uint32(0); i+1 < e.NDim; i++ {
				lead *= e.Shape[i]
			}
			matRows := e.Shape[e.NDim-2]
			last := e.Shape[e.NDim-1]
			nMats := lead / matRows
			if e.DType == 5 { // E2M1X2 values
				K := 2 * last
				per := matRows * (K / 2)
				for m := uint64(0); m < nMats; m++ {
					l3MatrixValues(nat[m*per:(m+1)*per], out[m*per:(m+1)*per], matRows, K)
				}
			} else if e.DType == 4 { // F8_E8M0 scales
				K := 32 * last
				per := matRows * (K / 32)
				for m := uint64(0); m < nMats; m++ {
					l3MatrixScales(nat[m*per:(m+1)*per], out[m*per:(m+1)*per], matRows, K)
				}
			} else {
				return fmt.Errorf("unexpected dtype %d for L3 layout on %q", e.DType, e.Name)
			}
		default:
			return fmt.Errorf("unknown layout %d on %q", e.Layout, e.Name)
		}
	}

	gotCRC := crc32.Checksum(out[:e.Bytes], castagnoliTable)
	if gotCRC != e.CRC32C {
		return fmt.Errorf("DSW tensor %q CRC32C mismatch: got %08x, want %08x", e.Name, gotCRC, e.CRC32C)
	}
	s.buf = out
	s.bufPos = 0
	s.emitted += int64(padded)
	s.hasher.Write(out)
	return nil
}

func (s *dswStream) Read(p []byte) (int, error) {
	if s.bufPos >= len(s.buf) {
		if s.curIndex >= len(s.entries) {
			if s.emitted != s.rec.Size {
				return 0, errors.New("DSW stream ended with unexpected byte count")
			}
			got := hex.EncodeToString(s.hasher.Sum(nil))
			if !strings.EqualFold(got, s.rec.SHA256) {
				return 0, fmt.Errorf("DSW stream SHA256 mismatch: got %s, want %s", got, s.rec.SHA256)
			}
			return 0, io.EOF
		}
		if err := s.buildNextTensor(); err != nil {
			return 0, err
		}
	}
	n := copy(p, s.buf[s.bufPos:])
	s.bufPos += n
	return n, nil
}

func (s *dswStream) Close() error {
	var firstErr error
	for k, f := range s.shards {
		if err := f.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
		delete(s.shards, k)
	}
	return firstErr
}
