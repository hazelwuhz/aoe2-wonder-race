#pragma once

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace aoe {

struct Json {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;

    const Json* find(const std::string& k) const {
        for (auto& kv : o)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
    bool has(const std::string& k) const { return find(k) != nullptr; }
    const Json& operator[](const std::string& k) const {
        if (const Json* p = find(k)) return *p;
        throw std::runtime_error("json missing key: " + k);
    }
    const Json& operator[](size_t i) const { return a.at(i); }
    double num(const std::string& k, double def = 0) const {
        if (const Json* p = find(k)) return p->n;
        return def;
    }
    int inum(const std::string& k, int def = 0) const {
        if (const Json* p = find(k)) return static_cast<int>(p->n);
        return def;
    }
    bool flag(const std::string& k, bool def = false) const {
        if (const Json* p = find(k)) return p->b;
        return def;
    }
    const std::string& str(const std::string& k, const std::string& def = "") const {
        if (const Json* p = find(k)) return p->s;
        return def;
    }
};

inline Json parse_json(const std::string& text) {
    size_t i = 0;
    auto skip = [&] {
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    };
    std::function<Json()> parse;
    parse = [&]() -> Json {
        skip();
        if (i >= text.size()) throw std::runtime_error("json truncated");
        char c = text[i];
        if (c == 'n') {
            i += 4;
            return Json{};
        }
        if (c == 't') {
            i += 4;
            Json j;
            j.type = Json::Bool;
            j.b = true;
            return j;
        }
        if (c == 'f') {
            i += 5;
            Json j;
            j.type = Json::Bool;
            j.b = false;
            return j;
        }
        if (c == '"') {
            ++i;
            std::string s;
            while (i < text.size() && text[i] != '"') {
                if (text[i] == '\\') throw std::runtime_error("json escape");
                s.push_back(text[i++]);
            }
            if (i >= text.size()) throw std::runtime_error("json string");
            ++i;
            Json j;
            j.type = Json::Str;
            j.s = std::move(s);
            return j;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            size_t start = i;
            if (text[i] == '-') ++i;
            while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) ++i;
            if (i < text.size() && text[i] == '.') {
                ++i;
                while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) ++i;
            }
            if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
                ++i;
                if (i < text.size() && (text[i] == '+' || text[i] == '-')) ++i;
                while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) ++i;
            }
            Json j;
            j.type = Json::Num;
            j.n = std::strtod(text.c_str() + start, nullptr);
            return j;
        }
        if (c == '[') {
            ++i;
            Json j;
            j.type = Json::Arr;
            skip();
            if (i < text.size() && text[i] == ']') {
                ++i;
                return j;
            }
            while (true) {
                j.a.push_back(parse());
                skip();
                if (i < text.size() && text[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < text.size() && text[i] == ']') {
                    ++i;
                    break;
                }
                throw std::runtime_error("json array");
            }
            return j;
        }
        if (c == '{') {
            ++i;
            Json j;
            j.type = Json::Obj;
            skip();
            if (i < text.size() && text[i] == '}') {
                ++i;
                return j;
            }
            while (true) {
                Json key = parse();
                skip();
                if (i >= text.size() || text[i] != ':') throw std::runtime_error("json object");
                ++i;
                Json val = parse();
                j.o.emplace_back(key.s, std::move(val));
                skip();
                if (i < text.size() && text[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < text.size() && text[i] == '}') {
                    ++i;
                    break;
                }
                throw std::runtime_error("json object end");
            }
            return j;
        }
        throw std::runtime_error(std::string("json bad char ") + c);
    };
    return parse();
}

inline Json load_json_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::stringstream buf;
    buf << in.rdbuf();
    return parse_json(buf.str());
}

}  // namespace aoe
