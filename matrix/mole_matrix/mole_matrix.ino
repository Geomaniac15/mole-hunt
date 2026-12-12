// Mole Hunt: the UNO Q's 8x13 LED matrix shows what the mole is doing.
// Linux calls "mole_mode" over the Router Bridge: 0 idle (slow heartbeat), 1 typing (ripple), 2 caught (flashing X), 3 win (skull).
#include <Arduino_RouterBridge.h>
#include "Arduino_LED_Matrix.h"

Arduino_LED_Matrix matrix;
const int W = 13, H = 8;
volatile int mode = 0;
uint8_t buf[W * H];
unsigned long t0 = 0;

int set_mode(int m) { mode = m; t0 = millis(); return m; }

const char *SKULL[H] = {
  "....#####....",
  "...#######...",
  "..##.###.##..",
  "..##.###.##..",
  "...#######...",
  "....#.#.#....",
  "....#####....",
  ".............",
};

void px(int x, int y, uint8_t v) { if (x >= 0 && x < W && y >= 0 && y < H) buf[y * W + x] = v; }

void setup() {
  matrix.begin();
  matrix.setGrayscaleBits(3);   // brightness 0..7
  Bridge.begin();
  Bridge.provide("mole_mode", set_mode);
}

void loop() {
  memset(buf, 0, sizeof(buf));
  unsigned long t = millis() - t0;
  if (mode == 1) {            // typing: bright ripples rolling outward from the middle
    float ph = t / 90.0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
      float d = sqrt((x - 6) * (x - 6) + (y - 3.5) * (y - 3.5) * 2.0);
      float s = sin(d * 1.3 - ph);
      px(x, y, s > 0.3 ? (uint8_t)(2 + 5 * s) : 0);
    }
  } else if (mode == 2) {     // caught: a big X inside a flashing frame
    bool on = (t / 250) % 2 == 0;
    for (int i = 0; i < H; i++) { px(2 + i + (i > 3), i, 7); px(10 - i - (i > 3), i, 7); }
    if (on) for (int x = 0; x < W; x++) { px(x, 0, 7); px(x, H - 1, 7); }
    if (on) for (int y = 0; y < H; y++) { px(0, y, 7); px(W - 1, y, 7); }
  } else if (mode == 3) {     // the mole wins: a pulsing skull
    uint8_t v = 3 + (uint8_t)(4 * (0.5 + 0.5 * sin(t / 200.0)));
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if (SKULL[y][x] == '#') px(x, y, v);
  } else {                    // idle: one pixel, slow heartbeat
    unsigned long c = t % 1600;
    uint8_t v = c < 120 ? 7 : c < 240 ? 2 : c < 360 ? 6 : c < 600 ? 1 : 0;
    px(6, 3, v);
  }
  matrix.draw(buf);
  delay(30);
}
