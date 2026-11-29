// std containers with non-trivial element types: vector<string> growth
// and resize, map<string,int>, and pointer arithmetic on a typedef
// pointee (std::string is std::__cxx11::basic_string, a typeref).
#include <cstdio>
#include <map>
#include <string>
#include <vector>

int main() {
  std::string buffer[3];
  std::string *p = buffer;
  size_t stride = (size_t)((char *)(p + 1) - (char *)p);
  printf("stride=%zu sizeof=%zu\n", stride, sizeof(std::string));

  std::vector<std::string> v;
  printf("cap0=%zu\n", v.capacity());
  v.reserve(8);
  printf("cap8=%zu\n", v.capacity());
  v.push_back("alpha");
  v.push_back("beta");
  v.push_back("gamma");
  v.push_back("delta");
  v.push_back("epsilon");
  v.push_back("zeta");
  printf("size=%zu cap=%zu\n", v.size(), v.capacity());

  size_t total = 0;
  for (const std::string &s : v) total += s.size();
  printf("total=%zu first=%s last=%s\n", total, v.front().c_str(), v.back().c_str());

  v.resize(3);
  printf("resized=%zu last=%s\n", v.size(), v.back().c_str());
  v.resize(5);
  printf("grown=%zu empty=%d\n", v.size(), (int)v[4].empty());

  std::map<std::string, int> counts;
  for (const std::string &s : v) counts[s] += 1;
  counts["alpha"] += 10;
  printf("alpha=%d missing=%d unique=%zu\n", counts["alpha"], counts.count("nope"), counts.size());

  std::string joined;
  for (std::map<std::string, int>::const_iterator it = counts.begin(); it != counts.end(); ++it) {
    joined += it->first;
    joined.push_back(',');
  }
  printf("joined=%s\n", joined.c_str());
  return 0;
}
