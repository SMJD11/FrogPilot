// Native Windows front end. All child paths are relative to this executable.
package main

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

var console = bufio.NewReader(os.Stdin)

func ask(prompt string) string {
	fmt.Print(prompt)
	answer, _ := console.ReadString('\n')
	return strings.ToLower(strings.TrimSpace(answer))
}

func run() error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	root := filepath.Dir(exe)
	py := filepath.Join(root, "runtime", "python.exe")
	if _, err := os.Stat(py); err != nil {
		return fmt.Errorf("Extract the entire ZIP before running FrogPilot CARLA.exe")
	}
	fmt.Println("FrogPilot   /   CARLA driving simulator")
	fmt.Println("Start the simulator first. Both driving models run on the Mac.")
	version := "1.0"
	switch ask("Simulator   [Enter] 1.0 (CarlaUnreal)    [9] 0.9.16 (CarlaUE4)    [T] test files: ") {
	case "t":
		version = "test"
	case "9", "0.9.16":
		version = "0.9.16"
	case "", "1", "1.0":
	default:
		return fmt.Errorf("Unknown simulator version")
	}
	args := []string{"-B", "-m", "bench", version}
	if version != "test" {
		mode := "live"
		drive := false
		switch ask("Mode        [Enter] Model Drive    [S] shadow    [R] record: ") {
		case "r":
			mode = "record"
		case "", "d":
			drive = true
		case "s":
		default:
			return fmt.Errorf("Unknown mode")
		}
		args = append(args, mode)
		if drive {
			args = append(args, "--drive")
			switch ask("Route       [Enter] Right turn     [L] Left turn    [D] Destination by spawn ID: ") {
			case "l":
				args = append(args, "--turn", "Left")
			case "d":
				start := ask("Start spawn ID [0]: ")
				if start == "" {
					start = "0"
				}
				dest := ask("Destination spawn ID: ")
				args = append(args, "--spawn", start, "--destination", dest)
			case "", "r":
			default:
				return fmt.Errorf("Unknown route")
			}
		}
		if ask("Cameras     [Enter] 1928 x 1208         [L] light 964 x 604: ") == "l" {
			args = append(args, "--light")
		}
		args = append(args, os.Args[1:]...)
	}
	child := exec.Command(py, args...)
	child.Dir = root
	child.Stdin, child.Stdout, child.Stderr = os.Stdin, os.Stdout, os.Stderr
	return child.Run()
}
func main() {
	status := 0
	if err := run(); err != nil {
		fmt.Println("Stopped:", err)
		status = 1
	}
	ask("Press Enter to close.")
	os.Exit(status)
}
