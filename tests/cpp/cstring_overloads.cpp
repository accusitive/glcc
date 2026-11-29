// C++ overloads of the C string functions: glibc declares the
// const-qualified spellings with an asm label under extern "C++", so
// strchr/strrchr/strstr/memchr calls must reach the C symbols, not
// mangled names with no definition.
#include <cstdio>
#include <cstring>

int main() {
  const char *line = "path/to/file.tar.gz";
  const char *slash = strchr(line, '/');
  const char *dot = strrchr(line, '.');
  const char *tar = strstr(line, ".tar");
  const char *ch = static_cast<const char *>(memchr(line, 'f', strlen(line)));
  const char *none = strchr(line, '#');

  char mutable_line[] = "a,b,c";
  char *comma = strchr(mutable_line, ',');
  if (comma) *comma = ';';

  printf("slash=%s dot=%s tar=%s ch=%c none=%s line=%s\n",
         slash ? slash : "-", dot ? dot : "-", tar ? tar : "-",
         ch ? *ch : '?', none ? none : "-", mutable_line);
  return 0;
}
