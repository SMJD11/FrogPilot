package main

import (
	"archive/zip"
	"bytes"
	"crypto/ed25519"
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func TestVerify(t *testing.T) {
	pub, priv, _ := ed25519.GenerateKey(nil)
	current := Release{3, strings.Repeat("e", 64), strings.Repeat("3", 64)}
	blob, _ := json.Marshal(current)
	sig := ed25519.Sign(priv, blob)
	encoded, _ := json.Marshal(Envelope{blob, sig})
	if r, e := validate(encoded, pub, Release{}); e != nil || r != current {
		t.Fatal("good release rejected")
	}
	if _, e := validate(encoded, pub, Release{Version: 4}); e == nil {
		t.Fatal("rollback accepted")
	}
	sig[2] ^= 1
	encoded, _ = json.Marshal(Envelope{blob, sig})
	if _, e := validate(encoded, pub, Release{}); e == nil {
		t.Fatal("bad signature accepted")
	}
}
func TestScope(t *testing.T) {
	for _, name := range []string{"../oops.py", "runtime/app/../x.py", "runtime/app/bad.exe", "runtime/app/D:/evil.py", "runtime/python.exe", "runtime/app/good.py"} {
		var b bytes.Buffer
		z := zip.NewWriter(&b)
		w, _ := z.Create(name)
		w.Write([]byte("hello"))
		z.Close()
		if (unpack(b.Bytes(), t.TempDir(), true) == nil) != (name == "runtime/app/good.py") {
			t.Fatal(name)
		}
	}
}
func TestLocalRelease(t *testing.T) {
	folder := os.Getenv("CHECK_RELEASE")
	if folder == "" {
		t.Skip()
	}
	key, e := os.ReadFile(folder + "/public.der")
	if e != nil {
		t.Fatal(e)
	}
	data, e := os.ReadFile(folder + "/release.json")
	if e != nil {
		t.Fatal(e)
	}
	r, e := validate(data, key[12:], Release{})
	if e != nil {
		t.Fatal(e)
	}
	root = folder
	tmp := t.TempDir()
	for i, d := range []string{r.Runtime, r.App} {
		b, e := bundle(nil, d, 128<<20)
		if e != nil {
			t.Fatal(e)
		}
		if e = unpack(b, tmp, i == 1); e != nil {
			t.Fatal(e)
		}
	}
	for _, n := range []string{"/runtime/python.exe", "/runtime/app/bench.py", "/runtime/app/live.py", "/runtime/_ssl.pyd"} {
		if _, e = os.Stat(tmp + n); e != nil {
			t.Fatal(e)
		}
	}
}
