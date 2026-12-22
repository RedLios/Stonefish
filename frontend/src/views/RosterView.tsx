import React, { useEffect, useMemo, useState } from "react";
import {
  api,
  type OperatorItem,
  type RosterEntry,
  type RosterResponse,
  type ScannedRosterItemDto,
} from "../api/client";

const PAGE_SIZE = 60;

function fileToDataUrl(file: File | Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("이미지 읽기 실패"));
    reader.readAsDataURL(file);
  });
}

export const RosterView: React.FC<{ advancedMode?: boolean }> = () => {
  const [ops, setOps] = useState<OperatorItem[]>([]);
  const [loadingOps, setLoadingOps] = useState(true);
  const [roster, setRoster] = useState<RosterResponse | null>(null);
  const [entries, setEntries] = useState<Record<string, RosterEntry>>({});
  const [restrictOwned, setRestrictOwned] = useState(false);
  const [defaultMax, setDefaultMax] = useState(true);

  // View filters & pagination
  const [query, setQuery] = useState("");
  const [profession, setProfession] = useState("ALL");
  const [onlyOwned, setOnlyOwned] = useState(false);
  const [page, setPage] = useState(0);
  const [showAllPages, setShowAllPages] = useState(false);

  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [banner, setBanner] = useState<{ kind: "ok" | "error" | "info"; text: string } | null>(
    null
  );

  // Screenshot / Clipboard Scanner state
  const [showScanner, setShowScanner] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [scanItems, setScanItems] = useState<(ScannedRosterItemDto & { selected: boolean })[]>([]);
  const [scanMeta, setScanMeta] = useState<string>("");
  const [scanOnlyUncertain, setScanOnlyUncertain] = useState(false);
  const [scanExcludeOwned, setScanExcludeOwned] = useState(false);

  const loadAll = () => {
    setLoadingOps(true);
    Promise.all([api.operators("", "ALL", 500), api.getRoster()])
      .then(([opRes, ros]) => {
        setOps(opRes.items);
        setRoster(ros);
        setEntries(ros.entries);
        setRestrictOwned(ros.restrict_to_owned);
        setDefaultMax(ros.default_max_level);
      })
      .catch((e) => setBanner({ kind: "error", text: String(e) }))
      .finally(() => setLoadingOps(false));
  };

  useEffect(() => {
    loadAll();
  }, []);

  const runImageScan = async (images: { name: string; data_url: string }[]) => {
    if (images.length === 0) return;
    setScanning(true);
    setBanner({
      kind: "info",
      text: `${images.length}장 이미지에서 오퍼레이터 카드 OCR 스캔 중...`,
    });
    try {
      const res = await api.scanRosterImages(images);
      setScanItems(res.items.map((it) => ({ ...it, selected: true })));
      setScanMeta(
        `엔진: ${res.engine_used} · 감지 카드 ${res.cards_detected}개 · 인식 ${res.items.length}명`
      );
      setBanner({
        kind: res.items.length > 0 ? "ok" : "info",
        text: `스캔 완료: ${res.items.length}명 인식됨 (미매칭 텍스트 ${res.unmatched_texts.length}건)`,
      });
    } catch (e) {
      setBanner({ kind: "error", text: `스캔 오류: ${String(e)}` });
    } finally {
      setScanning(false);
    }
  };

  // Global Ctrl+V clipboard paste listener when Scanner panel is open
  useEffect(() => {
    if (!showScanner) return;
    const onPaste = async (ev: ClipboardEvent) => {
      const items = ev.clipboardData?.items;
      if (!items) return;
      const imgs: { name: string; data_url: string }[] = [];
      for (const item of Array.from(items)) {
        if (item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            const dataUrl = await fileToDataUrl(blob);
            imgs.push({ name: `clipboard_${imgs.length}.png`, data_url: dataUrl });
          }
        }
      }
      if (imgs.length > 0) {
        ev.preventDefault();
        void runImageScan(imgs);
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [showScanner]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    if (files.length === 0) return;
    const imgs: { name: string; data_url: string }[] = [];
    for (const f of files.slice(0, 12)) {
      imgs.push({ name: f.name, data_url: await fileToDataUrl(f) });
    }
    e.target.value = "";
    void runImageScan(imgs);
  };

  const handleApplyScan = async () => {
    const picked = scanItems.filter((x) => x.selected);
    if (picked.length === 0) return;
    setSaving(true);
    try {
      const res = await api.applyScannedRoster(
        picked.map((x) => ({
          char_id: x.char_id,
          phase: x.phase,
          level: x.level,
          confidence: x.confidence,
        })),
        false,
        false
      );
      setRoster(res.roster);
      setEntries(res.roster.entries);
      setRestrictOwned(res.roster.restrict_to_owned);
      setDirty(false);
      setBanner({
        kind: "ok",
        text: `스캔 결과 ${res.applied_count}명 로스터 반영 완료 (총 보유 ${res.roster.owned_count}명)`,
      });
      setScanItems([]);
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setSaving(false);
    }
  };

  const filteredOps = useMemo(() => {
    const q = query.trim().toLowerCase();
    return ops.filter((op) => {
      if (profession !== "ALL" && op.profession !== profession) return false;
      const ent = entries[op.char_id];
      if (onlyOwned && !ent?.owned) return false;
      if (q) {
        const hay = `${op.name} ${op.appellation} ${op.char_id} ${op.group_id}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [ops, profession, onlyOwned, query, entries]);

  useEffect(() => {
    setPage(0);
  }, [query, profession, onlyOwned]);

  const totalPages = Math.max(1, Math.ceil(filteredOps.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages - 1);
  const displayedOps = useMemo(() => {
    if (showAllPages) return filteredOps;
    return filteredOps.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);
  }, [filteredOps, showAllPages, safePage]);

  const ownedCount = useMemo(
    () => Object.values(entries).filter((e) => e.owned).length,
    [entries]
  );

  const updateEntry = (op: OperatorItem, patch: Partial<RosterEntry>) => {
    setEntries((prev) => {
      const cur: RosterEntry = prev[op.char_id] || {
        char_id: op.char_id,
        owned: false,
        phase: Math.min(2, op.max_phase),
        level: Math.min(60, op.max_level),
        favor_percent: 100,
        skill_level: null,
        potential_rank: 0,
        equip_id: "",
        equip_level: 0,
        skill_slot_override: null,
      };
      return {
        ...prev,
        [op.char_id]: { ...cur, ...patch },
      };
    });
    setDirty(true);
  };

  const handleSave = async () => {
    setSaving(true);
    setBanner(null);
    try {
      const saved = await api.saveRoster({
        restrict_to_owned: restrictOwned,
        default_max_level: defaultMax,
        entries,
      });
      setRoster(saved);
      setEntries(saved.entries);
      setDirty(false);
      setBanner({ kind: "ok", text: `로스터 저장 완료 (보유 ${saved.owned_count}명)` });
    } catch (e) {
      setBanner({ kind: "error", text: String(e) });
    } finally {
      setSaving(false);
    }
  };

  const handleMarkVisibleOwned = (owned: boolean) => {
    setEntries((prev) => {
      const next = { ...prev };
      for (const op of filteredOps) {
        const cur = next[op.char_id] || {
          char_id: op.char_id,
          owned,
          phase: Math.min(2, op.max_phase),
          level: Math.min(60, op.max_level),
        };
        next[op.char_id] = { ...cur, owned };
      }
      return next;
    });
    setDirty(true);
  };

  const handleResetAllMax = () => {
    setEntries((prev) => {
      const next = { ...prev };
      for (const op of ops) {
        const cur = next[op.char_id];
        if (cur?.owned) {
          next[op.char_id] = { ...cur, phase: op.max_phase, level: op.max_level };
        }
      }
      return next;
    });
    setDirty(true);
  };

  const visibleScanItems = scanItems.filter((it) => {
    if (scanOnlyUncertain && !it.phase_uncertain && it.confidence >= 0.85) return false;
    if (scanExcludeOwned && it.already_owned) return false;
    return true;
  });

  return (
    <div className="sf-panel scroll-col" style={{ height: "100%", gap: 10 }}>
      <div className="panel-heading" style={{ marginBottom: 0, flexWrap: "wrap" }}>
        <div>
          <h3 className="panel-title">내 오퍼레이터 로스터</h3>
          <div className="panel-sub">
            보유 오퍼를 체크하거나 스크린샷/`Ctrl+V`로 일괄 등록하세요. 아래{" "}
            <b>AI 추천을 보유 오퍼로 제한</b>을 켜고 저장하면 맵 추천에 내 로스터가 반영됩니다.
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <span className="sf-pill">
            보유 {ownedCount} / {ops.length}명
          </span>
          <button
            className={`sf-btn sm ${showScanner ? "primary" : ""}`}
            onClick={() => setShowScanner((v) => !v)}
          >
            스크린샷·Ctrl+V 스캔
          </button>
          <button className="sf-btn sm" onClick={handleResetAllMax}>
            보유 전원 만렙
          </button>
          <button className="sf-btn primary" disabled={saving} onClick={handleSave}>
            {saving ? "저장 중..." : dirty ? "변경 사항 저장 *" : "로스터 저장"}
          </button>
        </div>
      </div>

      {banner && (
        <div className={`status-banner ${banner.kind === "info" ? "" : banner.kind}`}>
          {banner.text}
        </div>
      )}

      {/* Screenshot / Clipboard Roster Scanner Panel */}
      {showScanner && (
        <div
          className="stat-box"
          style={{
            borderColor: "rgba(250,204,21,0.5)",
            display: "flex",
            flexDirection: "column",
            gap: 8,
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: 8,
            }}
          >
            <div>
              <b style={{ color: "#fde047" }}>스크린샷 / 클립보드(Ctrl+V) 로스터 자동 스캐너</b>
              <div className="panel-sub">
                명일방주 오퍼레이터 목록 스크린샷을 업로드하거나, 이 패널이 열린 상태에서 바로{" "}
                <b>Ctrl+V</b>로 붙여넣으세요. {scanMeta && `(${scanMeta})`}
              </div>
            </div>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <label className="sf-btn sm primary" style={{ cursor: "pointer" }}>
                {scanning ? "스캔 중..." : "스크린샷 선택 (다중)"}
                <input
                  type="file"
                  accept="image/*"
                  multiple
                  disabled={scanning}
                  style={{ display: "none" }}
                  onChange={handleFileUpload}
                />
              </label>
              {scanItems.length > 0 && (
                <>
                  <button className="sf-btn sm success" onClick={handleApplyScan}>
                    선택 항목 반영 ({scanItems.filter((x) => x.selected).length}명)
                  </button>
                  <button className="sf-btn sm" onClick={() => setScanItems([])}>
                    초기화
                  </button>
                </>
              )}
            </div>
          </div>

          {scanItems.length > 0 && (
            <>
              <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
                <label className="sf-check">
                  <input
                    type="checkbox"
                    checked={scanOnlyUncertain}
                    onChange={(e) => setScanOnlyUncertain(e.target.checked)}
                  />
                  확인 필요 항목만 보기
                </label>
                <label className="sf-check">
                  <input
                    type="checkbox"
                    checked={scanExcludeOwned}
                    onChange={(e) => setScanExcludeOwned(e.target.checked)}
                  />
                  이미 등록된 오퍼 제외
                </label>
              </div>
              <div
                style={{
                  maxHeight: 200,
                  overflowY: "auto",
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))",
                  gap: 6,
                }}
              >
                {visibleScanItems.map((it) => (
                  <div
                    key={it.char_id}
                    className={`list-card ${it.selected ? "selected" : ""}`}
                    style={{ cursor: "default", padding: "6px 8px" }}
                  >
                    <label className="sf-check" style={{ flex: 1, minWidth: 0 }}>
                      <input
                        type="checkbox"
                        checked={it.selected}
                        onChange={(e) =>
                          setScanItems((prev) =>
                            prev.map((x) =>
                              x.char_id === it.char_id ? { ...x, selected: e.target.checked } : x
                            )
                          )
                        }
                      />
                      <div className="op-info-col">
                        <div className="op-name-line">
                          <span className={`rarity-${it.rarity}`}>{it.rarity}★</span>
                          <b>{it.name}</b>
                        </div>
                        <div style={{ fontSize: 10, color: it.phase_uncertain ? "#fb923c" : "var(--text-muted)" }}>
                          신뢰도 {(it.confidence * 100).toFixed(0)}%
                          {it.phase_uncertain ? " · 정예화 확인필요" : ""}
                        </div>
                      </div>
                    </label>
                    <div style={{ display: "flex", gap: 4, flexShrink: 0 }}>
                      <select
                        className="sf-select"
                        style={{ padding: "2px 4px", fontSize: 11 }}
                        value={it.phase}
                        onChange={(e) =>
                          setScanItems((prev) =>
                            prev.map((x) =>
                              x.char_id === it.char_id ? { ...x, phase: Number(e.target.value) } : x
                            )
                          )
                        }
                      >
                        <option value={0}>E0</option>
                        <option value={1}>E1</option>
                        <option value={2}>E2</option>
                      </select>
                      <input
                        className="sf-input"
                        type="number"
                        min={1}
                        max={90}
                        value={it.level}
                        style={{ width: 46, padding: "2px 4px", fontSize: 11 }}
                        onChange={(e) =>
                          setScanItems((prev) =>
                            prev.map((x) =>
                              x.char_id === it.char_id
                                ? { ...x, level: Math.max(1, Math.min(90, Number(e.target.value) || 1)) }
                                : x
                            )
                          )
                        }
                      />
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      )}

      {/* Separated View Filters + Saved AI Preferences */}
      <div className="toolbar-box" style={{ flexDirection: "column", alignItems: "stretch", gap: 8 }}>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
          <input
            className="sf-input"
            placeholder="오퍼레이터 검색..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            style={{ width: 200 }}
          />
          <select
            className="sf-select"
            value={profession}
            onChange={(e) => setProfession(e.target.value)}
          >
            <option value="ALL">전체 직군</option>
            <option value="PIONEER">뱅가드</option>
            <option value="WARRIOR">가드</option>
            <option value="TANK">디펜더</option>
            <option value="SNIPER">스나이퍼</option>
            <option value="CASTER">캐스터</option>
            <option value="MEDIC">메딕</option>
            <option value="SUPPORT">서포터</option>
            <option value="SPECIAL">스페셜리스트</option>
          </select>
          <label className="sf-check">
            <input
              type="checkbox"
              checked={onlyOwned}
              onChange={(e) => setOnlyOwned(e.target.checked)}
            />
            보유 오퍼만 보기
          </label>
          <div style={{ marginLeft: "auto", display: "flex", gap: 6, alignItems: "center" }}>
            <button className="sf-btn sm" onClick={() => handleMarkVisibleOwned(true)}>
              필터 결과 보유
            </button>
            <button className="sf-btn sm" onClick={() => handleMarkVisibleOwned(false)}>
              필터 결과 해제
            </button>
          </div>
        </div>

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: 12,
            alignItems: "center",
            paddingTop: 6,
            borderTop: "1px solid rgba(255,255,255,0.08)",
          }}
        >
          <span className="stat-label" style={{ color: "var(--gold-primary)" }}>
            AI 추천 반영 설정 (저장됨)
          </span>
          <label className="sf-check">
            <input
              type="checkbox"
              checked={restrictOwned}
              onChange={(e) => {
                setRestrictOwned(e.target.checked);
                setDirty(true);
              }}
            />
            AI 추천을 보유 오퍼로 제한
          </label>
          <label className="sf-check">
            <input
              type="checkbox"
              checked={defaultMax}
              onChange={(e) => {
                setDefaultMax(e.target.checked);
                setDirty(true);
              }}
            />
            미등록 오퍼 만렙 간주
          </label>

          <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 6, fontSize: 11 }}>
            <span className="panel-sub">표시 {filteredOps.length}명</span>
            {!showAllPages && totalPages > 1 && (
              <>
                <button
                  className="sf-btn sm"
                  disabled={safePage <= 0}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                >
                  이전
                </button>
                <span style={{ color: "var(--text-body)", fontFamily: "var(--font-mono)" }}>
                  {safePage + 1}/{totalPages}
                </span>
                <button
                  className="sf-btn sm"
                  disabled={safePage + 1 >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                >
                  다음
                </button>
              </>
            )}
            {filteredOps.length > PAGE_SIZE && (
              <button
                className="sf-btn sm"
                onClick={() => setShowAllPages((v) => !v)}
              >
                {showAllPages ? `${PAGE_SIZE}명씩 보기` : "전체 보기"}
              </button>
            )}
          </div>
        </div>
      </div>

      <div className="scroll-list">
        {loadingOps ? (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(310px, 1fr))", gap: 8 }}>
            <div className="skeleton-card" style={{ height: 52 }} />
            <div className="skeleton-card" style={{ height: 52 }} />
            <div className="skeleton-card" style={{ height: 52 }} />
            <div className="skeleton-card" style={{ height: 52 }} />
          </div>
        ) : (
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(315px, 1fr))",
              gap: 7,
            }}
          >
            {displayedOps.map((op) => {
              const ent: RosterEntry = entries[op.char_id] || {
                char_id: op.char_id,
                owned: false,
                phase: Math.min(2, op.max_phase),
                level: Math.min(60, op.max_level),
                favor_percent: 100,
                skill_level: null,
                potential_rank: 0,
                equip_id: "",
                equip_level: 0,
                skill_slot_override: null,
              };
              const modIds = op.modules?.equip_ids || [];
              const modTypes = op.modules?.type_names || [];
              const modNames = op.modules?.names || [];
              return (
                <div
                  key={op.char_id}
                  className={`list-card ${ent.owned ? "selected" : ""}`}
                  style={{
                    cursor: "pointer",
                    padding: "7px 10px",
                    opacity: ent.owned ? 1 : 0.72,
                    flexDirection: "column",
                    alignItems: "stretch",
                    gap: 6,
                  }}
                  onClick={(e) => {
                    // Toggle ownership when clicking card body (ignore direct clicks on form controls)
                    const el = e.target as HTMLElement;
                    if (el.closest("select, input, option, button, label")) return;
                    updateEntry(op, { owned: !ent.owned });
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8, width: "100%" }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8, flex: 1, minWidth: 0 }}>
                      <input
                        type="checkbox"
                        checked={ent.owned}
                        style={{ accentColor: "var(--gold-primary)", cursor: "pointer", flexShrink: 0 }}
                        onChange={(e) => updateEntry(op, { owned: e.target.checked })}
                      />
                      {op.avatar_url && (
                        <img
                          src={api.assetUrl(op.avatar_url) || undefined}
                          alt=""
                          loading="lazy"
                          style={{
                            width: 28,
                            height: 28,
                            objectFit: "cover",
                            border: "1px solid rgba(250,204,21,0.35)",
                            flexShrink: 0,
                          }}
                        />
                      )}
                      <div className="op-info-col">
                        <div className="op-name-line">
                          <span className={`rarity-${op.rarity}`}>{op.rarity}★</span>
                          <b title={op.name}>{op.name}</b>
                        </div>
                        <div style={{ fontSize: 10, color: "var(--text-muted)" }}>
                          {op.sub_profession_name}
                        </div>
                      </div>
                    </div>

                    {ent.owned ? (
                      <div style={{ display: "flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
                        <select
                          className="sf-select"
                          title="정예화"
                          style={{ padding: "3px 5px", fontSize: 11 }}
                          value={ent.phase}
                          onChange={(e) =>
                            updateEntry(op, { owned: true, phase: Number(e.target.value) })
                          }
                        >
                          <option value={0}>E0</option>
                          {op.max_phase >= 1 && <option value={1}>E1</option>}
                          {op.max_phase >= 2 && <option value={2}>E2</option>}
                        </select>
                        <input
                          className="sf-input"
                          title="레벨"
                          type="number"
                          min={1}
                          max={op.max_level}
                          value={ent.level}
                          style={{ width: 48, padding: "3px 5px", fontSize: 11 }}
                          onChange={(e) =>
                            updateEntry(op, {
                              owned: true,
                              level: Math.max(1, Math.min(op.max_level, Number(e.target.value) || 1)),
                            })
                          }
                        />
                      </div>
                    ) : (
                      <span className="panel-sub" style={{ fontSize: 10, flexShrink: 0 }}>
                        미보유
                      </span>
                    )}
                  </div>

                  {ent.owned && (
                    <div
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        alignItems: "center",
                        gap: 4,
                        paddingTop: 5,
                        borderTop: "1px solid rgba(255,255,255,0.07)",
                        fontSize: 10.5,
                      }}
                    >
                      <select
                        className="sf-select"
                        title="스킬 레벨 / 마스터리"
                        style={{ padding: "2px 4px", fontSize: 10.5 }}
                        value={ent.skill_level ?? ""}
                        onChange={(e) =>
                          updateEntry(op, {
                            owned: true,
                            skill_level: e.target.value === "" ? null : Number(e.target.value),
                          })
                        }
                      >
                        <option value="">스작 기본</option>
                        {[1, 2, 3, 4, 5, 6, 7].map((lv) => (
                          <option key={lv} value={lv}>
                            Lv{lv}
                          </option>
                        ))}
                        <option value={8}>M1</option>
                        <option value={9}>M2</option>
                        <option value={10}>M3</option>
                      </select>

                      <select
                        className="sf-select"
                        title="잠재능력"
                        style={{ padding: "2px 4px", fontSize: 10.5 }}
                        value={ent.potential_rank ?? 0}
                        onChange={(e) =>
                          updateEntry(op, {
                            owned: true,
                            potential_rank: Number(e.target.value),
                          })
                        }
                      >
                        {[0, 1, 2, 3, 4, 5].map((pr) => (
                          <option key={pr} value={pr}>
                            잠재 P{pr + 1}
                          </option>
                        ))}
                      </select>

                      <label
                        title="신뢰도 (%)"
                        style={{ display: "inline-flex", alignItems: "center", gap: 2, color: "var(--text-muted)" }}
                      >
                        <span>신뢰</span>
                        <input
                          className="sf-input"
                          type="number"
                          min={0}
                          max={100}
                          value={ent.favor_percent ?? 100}
                          style={{ width: 42, padding: "2px 4px", fontSize: 10.5 }}
                          onChange={(e) =>
                            updateEntry(op, {
                              owned: true,
                              favor_percent: Math.max(0, Math.min(100, Number(e.target.value) || 0)),
                            })
                          }
                        />
                        <span>%</span>
                      </label>

                      {modIds.length > 0 && (
                        <div style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
                          <select
                            className="sf-select"
                            title="모듈 선택"
                            style={{ padding: "2px 4px", fontSize: 10.5, maxWidth: 88 }}
                            value={ent.equip_id || ""}
                            onChange={(e) => {
                              const newId = e.target.value;
                              updateEntry(op, {
                                owned: true,
                                equip_id: newId,
                                equip_level: newId ? Math.max(1, ent.equip_level || 3) : 0,
                              });
                            }}
                          >
                            <option value="">모듈 없음</option>
                            {modIds.map((eid, i) => (
                              <option key={eid} value={eid} title={modNames[i] || eid}>
                                {modTypes[i] || eid}
                              </option>
                            ))}
                          </select>
                          {ent.equip_id && (
                            <select
                              className="sf-select"
                              title="모듈 단계"
                              style={{ padding: "2px 4px", fontSize: 10.5 }}
                              value={ent.equip_level ?? 3}
                              onChange={(e) =>
                                updateEntry(op, {
                                  owned: true,
                                  equip_level: Number(e.target.value),
                                })
                              }
                            >
                              <option value={1}>Lv1</option>
                              <option value={2}>Lv2</option>
                              <option value={3}>Lv3</option>
                            </select>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {roster && (
        <div className="panel-sub">
          저장 경로: <code>records/user_roster.json</code> · 총 오퍼레이터 {ops.length}명 중{" "}
          {ownedCount}명 등록됨
        </div>
      )}
    </div>
  );
};
