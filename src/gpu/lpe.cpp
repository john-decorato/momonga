#include "gpu/lpe.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <map>
#include <queue>
#include <set>
#include <unordered_map>

namespace pbrt {

namespace {

constexpr uint32_t SymBit(LpeSymbol s) {
    return 1u << static_cast<uint32_t>(s);
}

constexpr uint32_t kMaskCamera = SymBit(kLpeCamera);
constexpr uint32_t kMaskRD = SymBit(kLpeReflectDiffuse);
constexpr uint32_t kMaskTD = SymBit(kLpeTransmitDiffuse);
constexpr uint32_t kMaskRG = SymBit(kLpeReflectGlossy);
constexpr uint32_t kMaskTG = SymBit(kLpeTransmitGlossy);
constexpr uint32_t kMaskRS = SymBit(kLpeReflectSpecular);
constexpr uint32_t kMaskTS = SymBit(kLpeTransmitSpecular);
constexpr uint32_t kMaskV = SymBit(kLpeVolume);
constexpr uint32_t kMaskArea = SymBit(kLpeLightArea);
constexpr uint32_t kMaskPunct = SymBit(kLpeLightPunctual);
constexpr uint32_t kMaskEnv = SymBit(kLpeLightEnv);

constexpr uint32_t kMaskD = kMaskRD | kMaskTD;
constexpr uint32_t kMaskG = kMaskRG | kMaskTG;
constexpr uint32_t kMaskS = kMaskRS | kMaskTS;
constexpr uint32_t kMaskR = kMaskRD | kMaskRG | kMaskRS;
constexpr uint32_t kMaskT = kMaskTD | kMaskTG | kMaskTS;
constexpr uint32_t kMaskScatter = kMaskD | kMaskG | kMaskS | kMaskV;
constexpr uint32_t kMaskLight = kMaskArea | kMaskPunct | kMaskEnv;

constexpr uint32_t kNfaEpsilonMask = 0u;

struct NfaEdge {
    uint32_t symMask = kNfaEpsilonMask;
    uint32_t to = 0u;
    bool IsEpsilon() const { return symMask == kNfaEpsilonMask; }
};

struct NfaFrag {
    uint32_t start = 0u;
    uint32_t accept = 0u;
};

struct NfaBuilder {
    std::vector<std::vector<NfaEdge>> adj;

    uint32_t NewState() {
        uint32_t id = static_cast<uint32_t>(adj.size());
        adj.emplace_back();
        return id;
    }

    void AddEps(uint32_t from, uint32_t to) { adj[from].push_back({kNfaEpsilonMask, to}); }

    void AddSym(uint32_t from, uint32_t symMask, uint32_t to) {
        adj[from].push_back({symMask, to});
    }

    NfaFrag MakeAtom(uint32_t symMask) {
        uint32_t s = NewState();
        uint32_t a = NewState();
        AddSym(s, symMask, a);
        return {s, a};
    }

    NfaFrag MakeConcat(NfaFrag a, NfaFrag b) {
        AddEps(a.accept, b.start);
        return {a.start, b.accept};
    }

    NfaFrag MakeAlt(NfaFrag a, NfaFrag b) {
        uint32_t s = NewState();
        uint32_t acc = NewState();
        AddEps(s, a.start);
        AddEps(s, b.start);
        AddEps(a.accept, acc);
        AddEps(b.accept, acc);
        return {s, acc};
    }

    NfaFrag MakeStar(NfaFrag a) {
        uint32_t s = NewState();
        uint32_t acc = NewState();
        AddEps(s, a.start);
        AddEps(s, acc);
        AddEps(a.accept, a.start);
        AddEps(a.accept, acc);
        return {s, acc};
    }

    NfaFrag MakePlus(NfaFrag a) {
        uint32_t s = NewState();
        uint32_t acc = NewState();
        AddEps(s, a.start);
        AddEps(a.accept, a.start);
        AddEps(a.accept, acc);
        return {s, acc};
    }

    NfaFrag MakeOpt(NfaFrag a) {
        uint32_t s = NewState();
        uint32_t acc = NewState();
        AddEps(s, a.start);
        AddEps(s, acc);
        AddEps(a.accept, acc);
        return {s, acc};
    }
};

class LpeParser {
public:
    LpeParser(const std::string& expr, const std::vector<std::string>& lightGroupNames,
              NfaBuilder* nfa)
        : expr_(expr), lightGroupNames_(lightGroupNames), nfa_(nfa) {}

    bool Parse(NfaFrag* outFrag, uint16_t* outGroupMask, std::string* outErr) {
        SkipSpaces();
        if (pos_ >= expr_.size()) {
            SetErr("Empty LPE expression");
            if (outErr) *outErr = err_;
            return false;
        }
        if (!ParseAlt(outFrag)) {
            if (outErr) *outErr = err_;
            return false;
        }
        SkipSpaces();
        if (pos_ < expr_.size()) {
            SetErr(std::string("Unexpected trailing character '") + expr_[pos_] + "'");
            if (outErr) *outErr = err_;
            return false;
        }
        if (hasGroupTag_ && hasUntaggedLight_) {
            SetErr("LPE expression mixes light-group tag '" + firstGroupTag_ +
                   "' with untagged light event; split into separate LPE expressions");
            if (outErr) *outErr = err_;
            return false;
        }
        if (outGroupMask != nullptr) {
            *outGroupMask = hasGroupTag_ ? groupMask_ : 0xFFFFu;
        }
        return true;
    }

private:
    void SetErr(const std::string& msg) {
        if (err_.empty()) {
            err_ = msg + " at position " + std::to_string(pos_);
        }
    }

    void SkipSpaces() {
        while (pos_ < expr_.size() && (expr_[pos_] == ' ' || expr_[pos_] == '\t' ||
                                       expr_[pos_] == '\r' || expr_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool ParseAlt(NfaFrag* out) {
        NfaFrag lhs{};
        if (!ParseConcat(&lhs)) return false;
        while (true) {
            SkipSpaces();
            if (pos_ >= expr_.size() || expr_[pos_] != '|') break;
            ++pos_;
            NfaFrag rhs{};
            if (!ParseConcat(&rhs)) return false;
            lhs = nfa_->MakeAlt(lhs, rhs);
        }
        *out = lhs;
        return true;
    }

    bool ParseConcat(NfaFrag* out) {
        SkipSpaces();
        if (pos_ >= expr_.size() || expr_[pos_] == ')' || expr_[pos_] == '|') {
            SetErr("Expected LPE event or group");
            return false;
        }
        NfaFrag acc{};
        if (!ParseQuantified(&acc)) return false;
        while (true) {
            SkipSpaces();
            if (pos_ >= expr_.size() || expr_[pos_] == ')' || expr_[pos_] == '|') break;
            NfaFrag next{};
            if (!ParseQuantified(&next)) return false;
            acc = nfa_->MakeConcat(acc, next);
        }
        *out = acc;
        return true;
    }

    bool ParseQuantified(NfaFrag* out) {
        NfaFrag atom{};
        if (!ParseAtom(&atom)) return false;
        while (true) {
            SkipSpaces();
            if (pos_ >= expr_.size()) break;
            char c = expr_[pos_];
            if (c == '*') {
                ++pos_;
                atom = nfa_->MakeStar(atom);
            } else if (c == '+') {
                ++pos_;
                atom = nfa_->MakePlus(atom);
            } else if (c == '?') {
                ++pos_;
                atom = nfa_->MakeOpt(atom);
            } else {
                break;
            }
        }
        *out = atom;
        return true;
    }

    bool ParseAtom(NfaFrag* out) {
        SkipSpaces();
        if (pos_ >= expr_.size()) {
            SetErr("Unexpected end of LPE expression");
            return false;
        }
        char c = expr_[pos_];
        if (c == '(') {
            ++pos_;
            NfaFrag inner{};
            if (!ParseAlt(&inner)) return false;
            SkipSpaces();
            if (pos_ >= expr_.size() || expr_[pos_] != ')') {
                SetErr("Unclosed '(' in LPE expression");
                return false;
            }
            ++pos_;
            *out = inner;
            return true;
        }
        if (c == '<') {
            uint32_t mask = 0u;
            if (!ParseAngleEvent(&mask)) return false;
            *out = nfa_->MakeAtom(mask);
            return true;
        }
        if (c == '[') {
            uint32_t mask = 0u;
            if (!ParseCharClass(&mask)) return false;
            *out = nfa_->MakeAtom(mask);
            return true;
        }
        if (c == '*' || c == '+' || c == '?' || c == ')' || c == '|' || c == ']' || c == '>') {
            SetErr(std::string("Unexpected operator '") + c + "'");
            return false;
        }
        uint32_t mask = 0u;
        if (!DecodeSingleSymbol(c, &mask)) {
            SetErr(std::string("Unknown LPE event symbol '") + c + "'");
            return false;
        }
        if ((mask & kMaskLight) != 0u) {
            hasUntaggedLight_ = true;
        }
        ++pos_;
        *out = nfa_->MakeAtom(mask);
        return true;
    }

    static bool DecodeSingleSymbol(char c, uint32_t* outMask) {
        switch (c) {
        case 'C':
            *outMask = kMaskCamera;
            return true;
        case 'L':
            *outMask = kMaskLight;
            return true;
        case 'O':
            *outMask = kMaskArea;
            return true;
        case 'B':
            *outMask = kMaskEnv;
            return true;
        case 'D':
            *outMask = kMaskD;
            return true;
        case 'G':
            *outMask = kMaskG;
            return true;
        case 'S':
            *outMask = kMaskS;
            return true;
        case 'V':
            *outMask = kMaskV;
            return true;
        case 'R':
            *outMask = kMaskR;
            return true;
        case 'T':
            *outMask = kMaskT;
            return true;
        case '.':
            *outMask = kMaskScatter;
            return true;
        default:
            return false;
        }
    }

    bool RecordGroupTag(const std::string& grpName) {
        if (hasGroupTag_ && grpName != firstGroupTag_) {
            SetErr("LPE expression combines conflicting light groups '" + firstGroupTag_ +
                   "' and '" + grpName + "'; split into separate LPE expressions");
            return false;
        }
        if (!hasGroupTag_) {
            firstGroupTag_ = grpName;
            hasGroupTag_ = true;
        }
        if (lightGroupNames_.empty()) {
            if (grpName == "default") {
                groupMask_ |= 1u;
            }
            return true;
        }
        for (size_t i = 0u; i < lightGroupNames_.size() && i < kMaxLightGroups; ++i) {
            if (lightGroupNames_[i] == grpName) {
                groupMask_ |= static_cast<uint16_t>(1u << i);
                return true;
            }
        }
        return true;
    }

    bool ParseAngleEvent(uint32_t* outMask) {
        ++pos_;
        size_t closePos = expr_.find('>', pos_);
        if (closePos == std::string::npos) {
            SetErr("Unclosed '<' in LPE expression");
            return false;
        }
        std::string body = expr_.substr(pos_, closePos - pos_);
        pos_ = closePos + 1u;
        if (body.empty()) {
            SetErr("Empty '<>' event in LPE expression");
            return false;
        }

        if (body.size() >= 2u && (body[0] == 'L' || body[0] == 'O' || body[0] == 'B') &&
            body[1] == '.') {
            uint32_t lightMask =
                (body[0] == 'L') ? kMaskLight : ((body[0] == 'O') ? kMaskArea : kMaskEnv);
            std::string label = body.substr(2u);
            if (label.empty()) {
                SetErr("Missing light group name after '.' in '<" + body + ">'");
                return false;
            }
            if ((label.front() == '\'' && label.back() == '\'') ||
                (label.front() == '"' && label.back() == '"')) {
                if (label.size() < 2u) {
                    SetErr("Malformed quoted light group in '<" + body + ">'");
                    return false;
                }
                label = label.substr(1u, label.size() - 2u);
            } else if (label.front() == '\'' || label.back() == '\'' || label.front() == '"' ||
                       label.back() == '"') {
                SetErr("Unmatched quote in light group '<" + body + ">'");
                return false;
            }
            if (label.empty()) {
                SetErr("Empty light group name in '<" + body + ">'");
                return false;
            }
            if (!RecordGroupTag(label)) return false;
            *outMask = lightMask;
            return true;
        }

        if (body == "RD") {
            *outMask = kMaskRD;
            return true;
        }
        if (body == "TD") {
            *outMask = kMaskTD;
            return true;
        }
        if (body == "RG") {
            *outMask = kMaskRG;
            return true;
        }
        if (body == "TG") {
            *outMask = kMaskTG;
            return true;
        }
        if (body == "RS") {
            *outMask = kMaskRS;
            return true;
        }
        if (body == "TS") {
            *outMask = kMaskTS;
            return true;
        }
        if (body == "R." || body == "R") {
            *outMask = kMaskR;
            return true;
        }
        if (body == "T." || body == "T") {
            *outMask = kMaskT;
            return true;
        }
        if (body == "V" || body == "V.") {
            *outMask = kMaskV;
            return true;
        }
        if (body == "L" || body == "L.") {
            hasUntaggedLight_ = true;
            *outMask = kMaskLight;
            return true;
        }
        if (body == "O" || body == "O.") {
            hasUntaggedLight_ = true;
            *outMask = kMaskArea;
            return true;
        }
        if (body == "B" || body == "B.") {
            hasUntaggedLight_ = true;
            *outMask = kMaskEnv;
            return true;
        }
        if (body == "C" || body == "C.") {
            *outMask = kMaskCamera;
            return true;
        }
        if (body == "D" || body == ".D") {
            *outMask = kMaskD;
            return true;
        }
        if (body == "G" || body == ".G") {
            *outMask = kMaskG;
            return true;
        }
        if (body == "S" || body == ".S") {
            *outMask = kMaskS;
            return true;
        }
        if (body == ".." || body == ".") {
            *outMask = kMaskScatter;
            return true;
        }

        SetErr("Unknown angle-bracketed LPE event '<" + body + ">'");
        return false;
    }

    bool ParseCharClass(uint32_t* outMask) {
        ++pos_;
        bool negate = false;
        if (pos_ < expr_.size() && expr_[pos_] == '^') {
            negate = true;
            ++pos_;
        }
        uint32_t mask = 0u;
        bool anyItem = false;
        while (pos_ < expr_.size() && expr_[pos_] != ']') {
            char c = expr_[pos_];
            if (c == '<') {
                uint32_t sub = 0u;
                if (!ParseAngleEvent(&sub)) return false;
                mask |= sub;
                anyItem = true;
            } else {
                uint32_t sub = 0u;
                if (!DecodeSingleSymbol(c, &sub)) {
                    SetErr(std::string("Unknown symbol '") + c + "' in character class");
                    return false;
                }
                if (!negate && (sub & kMaskLight) != 0u) {
                    hasUntaggedLight_ = true;
                }
                ++pos_;
                mask |= sub;
                anyItem = true;
            }
        }
        if (pos_ >= expr_.size() || expr_[pos_] != ']') {
            SetErr("Unclosed '[' in LPE expression");
            return false;
        }
        ++pos_;
        if (!anyItem) {
            SetErr("Empty character class '[]' in LPE expression");
            return false;
        }
        if (negate) {
            uint32_t universe =
                ((mask & ~kMaskScatter) == 0u) ? kMaskScatter : (kMaskScatter | kMaskLight);
            mask = universe & ~mask;
            if (mask == 0u) {
                SetErr("Negated character class matches no LPE events");
                return false;
            }
            if ((mask & kMaskLight) != 0u) {
                hasUntaggedLight_ = true;
            }
        }
        *outMask = mask;
        return true;
    }

    const std::string& expr_;
    const std::vector<std::string>& lightGroupNames_;
    NfaBuilder* nfa_ = nullptr;
    size_t pos_ = 0u;
    bool hasGroupTag_ = false;
    bool hasUntaggedLight_ = false;
    std::string firstGroupTag_;
    uint16_t groupMask_ = 0u;
    std::string err_;
};

std::vector<uint32_t> EpsClosure(const NfaBuilder& nfa, const std::vector<uint32_t>& seeds) {
    std::vector<uint8_t> vis(nfa.adj.size(), 0u);
    std::vector<uint32_t> stack;
    stack.reserve(seeds.size() * 2u);
    for (uint32_t s : seeds) {
        if (s < nfa.adj.size() && !vis[s]) {
            vis[s] = 1u;
            stack.push_back(s);
        }
    }
    std::vector<uint32_t> out;
    while (!stack.empty()) {
        uint32_t u = stack.back();
        stack.pop_back();
        out.push_back(u);
        for (const NfaEdge& e : nfa.adj[u]) {
            if (e.IsEpsilon() && !vis[e.to]) {
                vis[e.to] = 1u;
                stack.push_back(e.to);
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<uint32_t> MoveSym(const NfaBuilder& nfa, const std::vector<uint32_t>& states,
                              uint32_t sym) {
    uint32_t bit = 1u << sym;
    std::vector<uint32_t> next;
    for (uint32_t u : states) {
        for (const NfaEdge& e : nfa.adj[u]) {
            if ((e.symMask & bit) != 0u) {
                next.push_back(e.to);
            }
        }
    }
    return EpsClosure(nfa, next);
}

struct RawDfa {
    std::vector<std::array<int32_t, kLpeSymbolCount>> trans;
    std::vector<uint16_t> accept;
};

RawDfa MinimizeDfa(const RawDfa& in) {
    const uint32_t n = static_cast<uint32_t>(in.trans.size());
    if (n <= 1u) return in;

    std::vector<uint32_t> cls(n, 0u);
    std::map<uint16_t, uint32_t> initMap;
    uint32_t numClasses = 0u;
    for (uint32_t s = 0u; s < n; ++s) {
        auto it = initMap.find(in.accept[s]);
        if (it == initMap.end()) {
            initMap[in.accept[s]] = numClasses;
            cls[s] = numClasses++;
        } else {
            cls[s] = it->second;
        }
    }

    while (true) {
        std::map<std::array<int32_t, kLpeSymbolCount + 1u>, uint32_t> sigMap;
        std::vector<uint32_t> nextCls(n, 0u);
        uint32_t nextCount = 0u;
        for (uint32_t s = 0u; s < n; ++s) {
            std::array<int32_t, kLpeSymbolCount + 1u> sig{};
            sig[0] = static_cast<int32_t>(cls[s]);
            for (uint32_t sym = 0u; sym < kLpeSymbolCount; ++sym) {
                int32_t dst = in.trans[s][sym];
                sig[sym + 1u] = (dst < 0) ? -1 : static_cast<int32_t>(cls[dst]);
            }
            auto it = sigMap.find(sig);
            if (it == sigMap.end()) {
                sigMap[sig] = nextCount;
                nextCls[s] = nextCount++;
            } else {
                nextCls[s] = it->second;
            }
        }
        cls = std::move(nextCls);
        if (nextCount == numClasses) break;
        numClasses = nextCount;
    }

    std::vector<int32_t> remap(numClasses, -1);
    uint32_t nextId = 0u;
    remap[cls[0]] = static_cast<int32_t>(nextId++);
    for (uint32_t s = 0u; s < n; ++s) {
        if (remap[cls[s]] < 0) {
            remap[cls[s]] = static_cast<int32_t>(nextId++);
        }
    }

    RawDfa out;
    out.trans.resize(numClasses);
    out.accept.assign(numClasses, 0u);
    std::vector<uint8_t> filled(numClasses, 0u);
    for (uint32_t s = 0u; s < n; ++s) {
        uint32_t dstState = static_cast<uint32_t>(remap[cls[s]]);
        if (filled[dstState]) continue;
        filled[dstState] = 1u;
        out.accept[dstState] = in.accept[s];
        for (uint32_t sym = 0u; sym < kLpeSymbolCount; ++sym) {
            int32_t t = in.trans[s][sym];
            out.trans[dstState][sym] = (t < 0) ? -1 : remap[cls[t]];
        }
    }
    return out;
}

} // namespace

bool CompileLpeSet(const std::vector<LpeSpec>& specs,
                   const std::vector<std::string>& lightGroupNames, GpuLpeDfa* outDfa,
                   std::string* outError) {
    if (outDfa == nullptr) {
        if (outError) *outError = "Output GpuLpeDfa pointer is null";
        return false;
    }
    *outDfa = GpuLpeDfa{};
    std::fill(std::begin(outDfa->transitions), std::end(outDfa->transitions), kLpeDeadState);
    std::fill(std::begin(outDfa->acceptMask), std::end(outDfa->acceptMask), uint16_t{0u});
    std::fill(std::begin(outDfa->aovGroupMask), std::end(outDfa->aovGroupMask), uint16_t{0xFFFFu});

    if (specs.empty()) {
        return true;
    }
    if (specs.size() > kMaxLpeAovs) {
        if (outError) {
            *outError = "Too many LPE AOVs (max " + std::to_string(kMaxLpeAovs) + ")";
        }
        return false;
    }

    NfaBuilder nfa;
    std::vector<uint32_t> acceptStates(specs.size(), 0u);
    std::vector<uint32_t> postCameraSeeds;

    for (size_t k = 0u; k < specs.size(); ++k) {
        if (specs[k].name.empty()) {
            if (outError) *outError = "LPE #" + std::to_string(k) + " has empty name";
            return false;
        }
        if (specs[k].expression.empty()) {
            if (outError) *outError = "LPE '" + specs[k].name + "' has empty expression";
            return false;
        }
        LpeParser parser(specs[k].expression, lightGroupNames, &nfa);
        NfaFrag frag{};
        uint16_t grpMask = 0xFFFFu;
        std::string parseErr;
        if (!parser.Parse(&frag, &grpMask, &parseErr)) {
            if (outError) *outError = "LPE '" + specs[k].name + "': " + parseErr;
            return false;
        }

        std::vector<uint32_t> startClos = EpsClosure(nfa, {frag.start});
        std::vector<uint32_t> afterC = MoveSym(nfa, startClos, kLpeCamera);
        if (afterC.empty()) {
            if (outError) {
                *outError = "LPE '" + specs[k].name + "' must start with camera event 'C'";
            }
            return false;
        }
        acceptStates[k] = frag.accept;
        outDfa->aovGroupMask[k] = grpMask;
        postCameraSeeds.insert(postCameraSeeds.end(), afterC.begin(), afterC.end());
    }

    std::vector<uint32_t> initSet = EpsClosure(nfa, postCameraSeeds);

    auto computeAcceptMask = [&](const std::vector<uint32_t>& stateSet) -> uint16_t {
        uint16_t mask = 0u;
        for (size_t k = 0u; k < acceptStates.size(); ++k) {
            if (std::binary_search(stateSet.begin(), stateSet.end(), acceptStates[k])) {
                mask |= static_cast<uint16_t>(1u << k);
            }
        }
        return mask;
    };

    constexpr uint32_t kMaxPreMinStates = 512u;
    std::map<std::vector<uint32_t>, uint32_t> setToId;
    std::vector<std::vector<uint32_t>> idToSet;
    RawDfa raw;

    setToId[initSet] = 0u;
    idToSet.push_back(initSet);
    raw.trans.emplace_back();
    raw.trans.back().fill(-1);
    raw.accept.push_back(computeAcceptMask(initSet));

    std::queue<uint32_t> bfs;
    bfs.push(0u);
    while (!bfs.empty()) {
        uint32_t u = bfs.front();
        bfs.pop();
        const std::vector<uint32_t> curSet = idToSet[u];
        for (uint32_t sym = 0u; sym < kLpeSymbolCount; ++sym) {
            std::vector<uint32_t> nextSet = MoveSym(nfa, curSet, sym);
            if (nextSet.empty()) {
                raw.trans[u][sym] = -1;
                continue;
            }
            auto it = setToId.find(nextSet);
            uint32_t dstId = 0u;
            if (it == setToId.end()) {
                dstId = static_cast<uint32_t>(idToSet.size());
                if (dstId >= kMaxPreMinStates) {
                    if (outError) {
                        *outError = "Combined LPE DFA exceeded state construction limit";
                    }
                    return false;
                }
                setToId[nextSet] = dstId;
                idToSet.push_back(nextSet);
                raw.trans.emplace_back();
                raw.trans.back().fill(-1);
                raw.accept.push_back(computeAcceptMask(nextSet));
                bfs.push(dstId);
            } else {
                dstId = it->second;
            }
            raw.trans[u][sym] = static_cast<int32_t>(dstId);
        }
    }

    RawDfa minDfa = MinimizeDfa(raw);
    if (minDfa.trans.size() > kMaxLpeDfaStates) {
        if (outError) {
            *outError = "Combined LPE DFA has " + std::to_string(minDfa.trans.size()) +
                        " states (max " + std::to_string(kMaxLpeDfaStates) + ")";
        }
        return false;
    }

    const uint32_t stateCount = static_cast<uint32_t>(minDfa.trans.size());
    outDfa->stateCount = stateCount;
    outDfa->aovCount = static_cast<uint32_t>(specs.size());
    outDfa->pad0 = 0u;
    outDfa->pad1 = 0u;
    for (uint32_t s = 0u; s < stateCount; ++s) {
        outDfa->acceptMask[s] = minDfa.accept[s];
        for (uint32_t sym = 0u; sym < kLpeSymbolCount; ++sym) {
            int32_t dst = minDfa.trans[s][sym];
            outDfa->transitions[s * kLpeSymbolCount + sym] =
                (dst < 0) ? kLpeDeadState : static_cast<uint8_t>(dst);
        }
    }
    return true;
}

std::string CryptoLayerPrefixId(const std::string& layerName) {
    uint32_t h =
        CryptoMurmurHash3_32(layerName.data(), static_cast<uint32_t>(layerName.size()), 0u);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%08x", h);
    return std::string(buf, 7u);
}

} // namespace pbrt
