// Wide, UTF-16, and UTF-32 string literals (L, u, U), their element
// sizes, and passing them to the wide libc functions.
#include <cstdio>
#include <cwchar>

template <typename C> static size_t length_of(const C *s) {
  size_t n = 0;
  while (s[n]) ++n;
  return n;
}

int main() {
  const wchar_t *wide = L"h\u00e9llo";
  const char16_t *utf16 = u"h\u00e9llo";
  const char32_t *utf32 = U"h\u00e9llo";

  printf("sizes=%zu/%zu/%zu lens=%zu/%zu/%zu\n", sizeof(wchar_t),
         sizeof(char16_t), sizeof(char32_t), wcslen(wide),
         length_of(utf16), length_of(utf32));
  printf("wide: %lc %lx %lx\n", wide[0], (unsigned long)wide[1],
         (unsigned long)wide[5]);
  printf("u16: %x %x %x\n", (unsigned)utf16[0], (unsigned)utf16[1],
         (unsigned)utf16[5]);
  printf("u32: %x %x %x\n", (unsigned)utf32[0], (unsigned)utf32[1],
         (unsigned)utf32[5]);

  wchar_t buf[16];
  wcscpy(buf, L"copy");
  printf("copy=%ls len=%zu\n", buf, wcslen(buf));
  return 0;
}
