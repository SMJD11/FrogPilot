// Foreground Windows launcher for one paired Mac's CARLA bench.
// No inbound listener, shell, elevation, startup task or vehicle interface.
package main

import (
	"archive/zip"
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// Set at build time. All three are public.
var host, cert64, verify64 string
var root string

type Release struct {
	Version int64
	Runtime string
	App     string
}
type Envelope struct{ Data, Signature []byte }

func validate(payload []byte, key ed25519.PublicKey, old Release) (Release, error) {
	var env Envelope
	var r Release
	if json.Unmarshal(payload, &env) != nil || len(key) != 32 || !ed25519.Verify(key, env.Data, env.Signature) {
		return r, errors.New("invalid Mac release signature")
	}
	if json.Unmarshal(env.Data, &r) != nil || r.Version <= 0 || r.Version < old.Version || (r.Version == old.Version && r != old) {
		return r, errors.New("invalid or replayed release")
	}
	for _, s := range []string{r.Runtime, r.App} {
		if v, e := hex.DecodeString(s); e != nil || len(v) != 32 {
			return r, errors.New("bad digest")
		}
	}
	return r, nil
}

func get(client *http.Client, name string, limit int64) ([]byte, error) {
	resp, err := client.Get("https://" + host + ":45874/" + name)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return nil, fmt.Errorf("Mac returned %s", resp.Status)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if int64(len(data)) > limit {
		return nil, errors.New("oversized download")
	}
	return data, err
}

func save(path string, data []byte) error {
	f, err := os.CreateTemp(root, "new-")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if _, err = f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

func bundle(client *http.Client, digest string, limit int64) ([]byte, error) {
	cache := filepath.Join(root, digest+".zip")
	if st, e := os.Stat(cache); e == nil && st.Size() <= limit {
		if b, e := os.ReadFile(cache); e == nil && fmt.Sprintf("%x", sha256.Sum256(b)) == digest {
			return b, nil
		}
	}
	fmt.Println("Fetching verified CARLA bundle", digest[:12])
	b, e := get(client, digest+".zip", limit)
	if e != nil {
		return nil, e
	}
	if fmt.Sprintf("%x", sha256.Sum256(b)) != digest {
		return nil, errors.New("bundle digest mismatch")
	}
	return b, save(cache, b)
}

func unpack(buf []byte, folder string, app bool) error {
	z, e := zip.NewReader(bytes.NewReader(buf), int64(len(buf)))
	if e != nil {
		return e
	}
	left := int64(512 << 20)
	for _, f := range z.File {
		name := f.Name
		if !filepath.IsLocal(name) || strings.ContainsAny(name, "\\:") || filepath.ToSlash(filepath.Clean(name)) != name ||
			!f.Mode().IsRegular() || !strings.HasPrefix(name, "runtime/") || strings.HasPrefix(name, "runtime/app/") != app ||
			(app && !strings.HasSuffix(name, ".py")) {
			return errors.New("unexpected archive entry")
		}
		path := filepath.Join(folder, name)
		if e = os.MkdirAll(filepath.Dir(path), 0700); e != nil {
			return e
		}
		src, e := f.Open()
		if e != nil {
			return e
		}
		dst, e := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		if e != nil {
			src.Close()
			return e
		}
		n, e := io.Copy(dst, io.LimitReader(src, left+1))
		src.Close()
		closeErr := dst.Close()
		left -= n
		if e != nil || closeErr != nil || left < 0 {
			return errors.New("failed to extract bundle")
		}
	}
	return nil
}

func run(client *http.Client, cert []byte, key ed25519.PublicKey, token string) (bool, error) {
	var old Release
	path := filepath.Join(root, "release.json")
	if stored, err := os.ReadFile(path); err == nil {
		if old, err = validate(stored, key, Release{}); err != nil {
			return false, err
		}
	} else if !os.IsNotExist(err) {
		return false, err
	}
	data, err := get(client, "release.json", 8192)
	if err != nil {
		return true, err
	}
	r, err := validate(data, key, old)
	if err != nil {
		return false, err
	}
	fmt.Println("Verified release", r.Version)
	dir, err := os.MkdirTemp(root, "session-")
	if err != nil {
		return false, err
	}
	defer os.RemoveAll(dir) // Only this launch's private staging directory.
	for i, digest := range []string{r.Runtime, r.App} {
		limit := int64(128 << 20)
		if i == 1 {
			limit = 2 << 20
		}
		buf, e := bundle(client, digest, limit)
		if e != nil {
			return true, e
		}
		if e = unpack(buf, dir, i == 1); e != nil {
			return false, e
		}
	}
	py := filepath.Join(dir, "runtime", "python.exe")
	cmd := exec.Command(py, "-B", "-m", "bench", "test")
	cmd.Dir = dir
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err = cmd.Run(); err != nil {
		return false, fmt.Errorf("startup tests failed, release not activated: %w", err)
	}
	if err = save(path, data); err != nil {
		return false, err
	}
	versionFile := filepath.Join(root, "simulator.txt")
	version, _ := os.ReadFile(versionFile)
	if string(version) != "1.0" && string(version) != "0.9.16" {
		fmt.Print("First run only. CARLA [Enter] 1.0 or [9] 0.9.16: ")
		var v string
		fmt.Scanln(&v)
		switch v {
		case "", "1", "1.0":
			version = []byte("1.0")
		case "9", "0.9.16":
			version = []byte("0.9.16")
		default:
			return false, errors.New("unknown simulator version")
		}
		if err = save(versionFile, version); err != nil {
			return false, err
		}
	}
	cmd = exec.Command(py, "-B", "-u", "-m", "bench", string(version), "live", "--lexus", "--auto")
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "BENCH_HOST="+host, "BENCH_CERT="+base64.StdEncoding.EncodeToString(cert),
		"BENCH_CLIENT="+token, "BENCH_VERSION="+strconv.FormatInt(r.Version, 10))
	cmd.Stdout, cmd.Stderr, cmd.Stdin = os.Stdout, os.Stderr, os.Stdin
	err = cmd.Run()
	if x, ok := err.(*exec.ExitError); ok && x.ExitCode() == 75 {
		return true, errors.New("session ended or new version available")
	}
	return false, err
}

func main() {
	var e error
	root, e = os.UserCacheDir()
	if e != nil {
		panic(e)
	}
	root = filepath.Join(root, "FrogPilot-CARLA")
	if e = os.MkdirAll(root, 0700); e != nil {
		panic(e)
	}
	fmt.Println("FrogPilot CARLA | Cheddar + Alpamayo | close this window to disconnect")
	fmt.Println("Test logs:", root)
	tokenPath := filepath.Join(root, "client.id")
	b, e := os.ReadFile(tokenPath)
	if os.IsNotExist(e) {
		b = make([]byte, 32)
		if _, e = rand.Read(b); e != nil {
			panic(e)
		}
		if e = save(tokenPath, b); e != nil {
			panic(e)
		}
	}
	if e != nil || len(b) != 32 {
		panic("cannot read local pairing")
	}
	cert, _ := base64.StdEncoding.DecodeString(cert64)
	key, _ := base64.StdEncoding.DecodeString(verify64)
	roots := x509.NewCertPool()
	if !roots.AppendCertsFromPEM(cert) {
		panic("invalid pinned certificate")
	}
	client := &http.Client{Timeout: 3 * time.Minute, Transport: &http.Transport{TLSClientConfig: &tls.Config{
		RootCAs: roots, ServerName: "carla-bench.local", MinVersion: tls.VersionTLS13}},
		CheckRedirect: func(*http.Request, []*http.Request) error { return errors.New("redirect blocked") }}
	for {
		retry, err := run(client, cert, key, hex.EncodeToString(b))
		if err == nil {
			return
		}
		if !retry {
			fmt.Println("Stopped:", err)
			fmt.Println("Press Enter to close.")
			fmt.Scanln()
			return
		}
		fmt.Println("Waiting for Mac. Retrying in 6s.", err)
		time.Sleep(6 * time.Second)
	}
}
