// cvt1.32: the built bundle in a small OFX host (host/, from LTX Inpaint Video), with a throwaway home folder.
// The frame is read only inside a render of the node: Copy for LLM asks for one through a script, this test
// plays the host that renders, and the picture handed to the next step must be the Reference Frame's. The
// host records any picture read outside a render as an error. The mask is the picture's alpha, since the host
// leaves optional inputs unconnected.
//
//   test_node <LTXInpaintStill.ofx>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>

#include "host/ofx_host.h"

using namespace systest;

static int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                      \
    }                                                                  \
  } while (0)

static std::string statusOf(Instance& node) {
  std::string s = node.getString("status");
  for (char& c : s)
    if (c == '\n') c = ' ';
  return s;
}

static bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// Each frame its own gray, 0.1 + 0.01 * frame, and a disc in the alpha: the mask.
static void scene(int f, int w, int h, std::vector<float>& px) {
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      float* p = &px[(size_t(y) * w + x) * 4];
      p[0] = p[1] = p[2] = 0.1f + 0.01f * f;
      p[3] = std::hypot(x - w / 2.0f, y - h / 2.0f) < 20.0f ? 1.0f : 0.0f;
    }
}

// The plugin asks for a render through a script. Here that script leaves a note, and this is the host that renders.
static std::string gNote;
static std::set<int> gFail;  // frames the host doesn't deliver
static int gRenders = 0;

static void makeRenderScript(const std::string& home) {
  gNote = home + "/render";
  std::ofstream(home + "/render.sh") << "[ \"$3\" = --abort ] && { touch '" << gNote << ".abort'; exit 0; }\n"
                                     << "rm -f '" << gNote << ".done'\necho \"$3 $4 $5\" > '" << gNote << ".part'\nmv '" << gNote
                                     << ".part' '" << gNote << "'\nwhile [ ! -f '" << gNote << ".done' ]; do sleep 0.02; done\n"
                                     << "cat '" << gNote << ".done'\n";
  setenv("LTXIS_TEST_RENDER", (home + "/render.sh").c_str(), 1);
}

static void renderIfAsked(Instance& node) {
  std::ifstream in(gNote);
  std::string token;
  int first = 0, last = -1;
  if (!(in >> token >> first >> last)) return;
  in.close();
  unlink(gNote.c_str());
  ++gRenders;
  CHECK(first == last);  // one frame
  node.render(first);    // the viewer, before the token is there: not part of the reading
  node.setString("readToken", token);
  if (!gFail.count(first)) CHECK(node.render(first).status == kOfxStatOK);
  std::ofstream(gNote + ".tmp") << (gFail.empty() ? "LTXIS RENDERED\n" : "LTXIS PROBLEM the render failed\n");
  rename((gNote + ".tmp").c_str(), (gNote + ".done").c_str());
}

// Presses a button and waits for what it reads in the background, as a host's event loop would.
static void press(Instance& node, const char* button) {
  const auto t0 = std::chrono::steady_clock::now();
  node.press(button);
  CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(500));  // the host is never kept waiting
  for (int i = 0; i < 1200; ++i) {
    node.pumpUi();
    renderIfAsked(node);
    if (!has(statusOf(node), "Reading ")) return;
    usleep(25000);
  }
  CHECK(!"the reading never ended");
}

static float halfToFloat(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 1024), e - 25);
  return (h & 0x8000) ? -v : v;
}

static bool waitFor(const std::string& path) {
  struct stat st {};
  for (int i = 0; i < 200 && stat(path.c_str(), &st) != 0; ++i) usleep(25000);
  return stat(path.c_str(), &st) == 0;
}

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: test_node BUNDLE_BINARY\n"), 2;
  char tmpl[] = "/tmp/ltxis_test_XXXXXX";
  const std::string home = mkdtemp(tmpl);
  setenv("HOME", home.c_str(), 1);
  setenv("LTXIS_TEST", "1", 1);  // no message windows
  makeRenderScript(home);
  // A stand-in for the LTX runtime's Python: Copy for LLM hands it the staged picture, which it keeps for the test.
  const std::string python = home + "/python";
  std::ofstream(python) << "#!/bin/sh\ncp \"$4\" '" << home << "/picture.bin'\necho \"$6\" > '" << home << "/frame.part'\nmv '"
                        << home << "/frame.part' '" << home << "/frame.txt'\n";
  chmod(python.c_str(), 0755);
  mkdir((home + "/.config").c_str(), 0755);
  mkdir((home + "/.config/ltx-alphagen").c_str(), 0755);
  std::ofstream(home + "/.config/ltx-alphagen/config.conf") << "ltx_python=" << python << "\n";

  Host host(argv[1]);
  if (!host.loaded()) return std::fprintf(stderr, "%s\n", host.loadError().c_str()), 1;
  CHECK(host.describe() == kOfxStatOK);

  {  // Copy for LLM reads the Reference Frame, inside a render of the node, and nowhere else
    auto node = host.createInstance(320, 180, 9, scene);
    node->setInt("referenceFrame", 5);
    node->setBool("referenceSet", true);
    press(*node, "copyForLlm");
    CHECK(gRenders == 1);
    CHECK(has(statusOf(*node), "Copied for LLM from frame 5"));
    CHECK(waitFor(home + "/frame.txt"));
    std::ifstream in(home + "/picture.bin", std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    uint32_t header[6] = {};
    CHECK(bytes.size() > sizeof header);
    if (bytes.size() > sizeof header) {
      std::memcpy(header, bytes.data(), sizeof header);
      CHECK(header[2] == 320 && header[3] == 180 && header[5] == 3);
      uint16_t first = 0;
      std::memcpy(&first, bytes.data() + sizeof header, 2);
      CHECK(std::fabs(halfToFloat(first) - 0.15f) < 1e-3f);  // frame 5's gray, not the frame on screen (0)
    }
  }
  {  // a frame the host never draws: said so, nothing started
    unlink((home + "/frame.txt").c_str());
    gFail = {3};
    auto node = host.createInstance(320, 180, 9, scene);
    node->setInt("referenceFrame", 3);
    node->setBool("referenceSet", true);
    press(*node, "copyForLlm");
    CHECK(has(statusOf(*node), "render"));
    CHECK(!has(statusOf(*node), "Copied"));
    gFail.clear();
  }
  {  // Process before Setup: refused at once, nothing read
    const int before = gRenders;
    auto node = host.createInstance(320, 180, 9, scene);
    press(*node, "process");
    CHECK(gRenders == before);
    CHECK(has(statusOf(*node), "Setup"));
  }
  for (const auto& e : host.errors) std::fprintf(stderr, "host: %s\n", e.c_str()), ++failures;
  std::printf(failures ? "test_node: %d FAILED\n" : "test_node: all passed\n", failures);
  return failures ? 1 : 0;
}
