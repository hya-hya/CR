#pragma once

void *parse_json_text(const char *text) {
  if (!g_json_parse || !text) return nullptr;
  LibgString s;
  if (!initialize_libg_string(text, &s) || s.byte_length < 2) return nullptr;
  return g_json_parse(&s, nullptr, 100);
}

void release_json_object(void *obj) {
  if (!obj) return;
  auto **vt = read_field<void **>(obj, 0);
  if (vt && vt[1]) reinterpret_cast<void (*)(void *)>(vt[1])(obj);
}
