/* GLFW dispatch shim for the single-window, display-only replay worker.
 * The remaining GLFW symbols resolve through the linked, original library.
 * Consume robot keys before MuJoCo's adapter handles visualization shortcuts.
 */
#include <stddef.h>

typedef struct GLFWwindow GLFWwindow;
typedef void (*KeyCallback)(GLFWwindow*, int, int, int, int);
typedef KeyCallback (*SetKeyCallback)(GLFWwindow*, KeyCallback);
typedef int (*GetKeyFn)(GLFWwindow*, int);
typedef int (*GetWindowAttribFn)(GLFWwindow*, int);
typedef void (*RobotKeyCallback)(int, int);

static SetKeyCallback set_original;
static GetKeyFn get_key_fn;
static GetWindowAttribFn get_window_attrib_fn;
static KeyCallback native_callback;
static RobotKeyCallback robot_callback;
static GLFWwindow* active_window;
static unsigned char reserved[512];

void wheelleg_configure_keys(SetKeyCallback setter, GetKeyFn getter,
                            GetWindowAttribFn attrib_getter,
                            RobotKeyCallback callback,
                            const int* keys, size_t count) {
  set_original = setter;
  get_key_fn = getter;
  get_window_attrib_fn = attrib_getter;
  robot_callback = callback;
  for (size_t i = 0; i < count; ++i) {
    if (keys[i] >= 0 && keys[i] < 512) reserved[keys[i]] = 1;
  }
}

int wheelleg_poll_held_keys(const int* keys, size_t count, int* out_keys) {
  if (!active_window || !get_key_fn) return -1;
  /* GLFW_FOCUSED = 0x00020001 */
  if (get_window_attrib_fn && !get_window_attrib_fn(active_window, 0x00020001)) {
    return 0;
  }
  /* Ignore robot hold keys while Ctrl/Alt/Super modifiers are physically held. */
  if (get_key_fn(active_window, 341) == 1 || get_key_fn(active_window, 345) == 1 ||
      get_key_fn(active_window, 342) == 1 || get_key_fn(active_window, 346) == 1 ||
      get_key_fn(active_window, 343) == 1 || get_key_fn(active_window, 347) == 1) {
    return 0;
  }
  int n = 0;
  for (size_t i = 0; i < count; ++i) {
    int k = keys[i];
    if (k >= 0 && k < 512 && get_key_fn(active_window, k) == 1) {
      out_keys[n++] = k;
    }
  }
  return n;
}

static void dispatch_key(GLFWwindow* window, int key, int scan, int action, int mods) {
  active_window = window;
  /* Always forward release to robot_callback so held state never sticks if Ctrl/Alt was pressed mid-hold. */
  if (action == 0 && key >= 0 && key < 512 && reserved[key] && robot_callback) {
    robot_callback(key, 0);
  }
  /* Shift is allowed (notably '+'); Ctrl/Alt/Super retain native UI meaning. */
  if (key >= 0 && key < 512 && reserved[key] && !(mods & (2 | 4 | 8))) {
    if ((action == 1 || action == 2) && robot_callback) {
      robot_callback(key, action);  /* GLFW_PRESS=1, GLFW_REPEAT=2 */
    }
    return;  /* Consume press/release/repeat so MuJoCo shortcuts don't fire. */
  }
  if (native_callback) native_callback(window, key, scan, action, mods);
}

KeyCallback glfwSetKeyCallback(GLFWwindow* window, KeyCallback callback) {
  KeyCallback previous = native_callback;
  active_window = callback ? window : NULL;
  native_callback = callback;
  set_original(window, callback ? dispatch_key : NULL);
  return previous;
}
