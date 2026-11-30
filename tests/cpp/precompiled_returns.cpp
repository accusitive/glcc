// Calls into precompiled libstdc++ functions that return std::string by
// value: EDG spells the hidden out-pointer as an explicit leading
// parameter, which must travel in the ABI's struct-return location.
#include <cstdio>
#include <locale>
#include <string>
#include <vector>

int main() {
  std::string number = std::to_string(42);
  std::string real = std::to_string(2.5);
  printf("%s %s\n", number.c_str(), real.c_str());

  const std::string name = std::locale::classic().name();
  printf("locale=[%s]\n", name.c_str());

  std::vector<std::string> parts;
  parts.push_back(std::string(3, 'x'));
  parts.push_back(std::to_string(1000));
  std::string joined;
  for (const std::string &p : parts) joined += p + ",";
  printf("joined=%s\n", joined.c_str());

  // std::stoi/stoll return by value too (integers, but also exercise
  // throwing paths from the precompiled library).
  printf("%d %lld\n", std::stoi("  -123 "), (long long)std::stoll("9000000000"));
  return 0;
}
