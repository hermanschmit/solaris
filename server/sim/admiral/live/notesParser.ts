import { RESEARCH_TYPES_NOT_RANDOM } from "@solaris/common";
import {
    NeutralBorderPosture,
    NotesDirectives,
    NotesParseResult,
    OperatingMode,
} from "./types";

const START_MARKER = /^#\s*===\s*AI\s*===\s*$/i;
const END_MARKER = /^#\s*===\s*END\s+AI\s*===\s*$/i;

const VALID_MODES = new Set<OperatingMode>([
    "paused",
    "advisor",
    "approval",
    "autonomous",
    "override",
]);
const VALID_TECHS = new Set<string>(RESEARCH_TYPES_NOT_RANDOM);

export interface ParsedAttackTarget {
    target: string;
    startTick: number | null;
}

const SOLARIS_PLAYER_MENTION_RE = /^\{\{p\/([^/]+)\/(.+?)\}\}$/;

const normalizeMentionTarget = (raw: string): string => {
    const t = raw.trim();
    const m = SOLARIS_PLAYER_MENTION_RE.exec(t);
    if (m) {
        return m[1].trim();
    }
    return t;
};

/**
 * Parses an `attack:` entry of the form:
 * - `PlayerAlias` (immediate attack),
 * - `(PlayerAlias, 120)` (tuple with absolute target landing tick — safe in
 *   Solaris's Notes UI, where `@120` is stripped by `MentionHelper`), or
 * - `PlayerAlias@120` (legacy/CLI form).
 *
 * Also unwraps Solaris static player mentions (`{{p/<id>/<name>}}`) to `<id>`.
 * Returns `null` if malformed.
 */
export function parseAttackTargetSpec(raw: string): ParsedAttackTarget | null {
    const trimmed = raw.trim();
    if (!trimmed) return null;

    // Tuple form: `(PlayerAlias, 120)` or `('Player Two', 120)`
    if (trimmed.startsWith("(") && trimmed.endsWith(")")) {
        const inner = trimmed.slice(1, -1).trim();
        let inSingle = false;
        let inDouble = false;
        let commaIdx = -1;
        for (let i = 0; i < inner.length; i++) {
            const ch = inner[i];
            if (ch === "'" && !inDouble) inSingle = !inSingle;
            else if (ch === '"' && !inSingle) inDouble = !inDouble;
            else if (ch === "," && !inSingle && !inDouble) {
                commaIdx = i;
            }
        }
        if (inSingle || inDouble || commaIdx < 0) {
            return null;
        }
        const target = normalizeMentionTarget(
            unquote(inner.slice(0, commaIdx)),
        );
        const tickStr = unquote(inner.slice(commaIdx + 1));
        if (!target || !/^\d+$/.test(tickStr)) {
            return null;
        }
        const tick = Number(tickStr);
        if (!Number.isSafeInteger(tick) || tick < 0) {
            return null;
        }
        return { target, startTick: tick };
    }

    const atIdx = trimmed.lastIndexOf("@");
    if (atIdx < 0) {
        return { target: normalizeMentionTarget(trimmed), startTick: null };
    }
    const target = normalizeMentionTarget(unquote(trimmed.slice(0, atIdx)));
    const tickStr = trimmed.slice(atIdx + 1).trim();
    if (!target || !/^\d+$/.test(tickStr)) {
        return null;
    }
    const tick = Number(tickStr);
    if (!Number.isSafeInteger(tick) || tick < 0) {
        return null;
    }
    return { target, startTick: tick };
}

export const defaultNotesDirectives = (): NotesDirectives => ({
    attack: [],
    truce: [],
    expectTech: [],
});

const stripInlineComment = (raw: string): string => {
    let inSingle = false;
    let inDouble = false;
    for (let i = 0; i < raw.length; i++) {
        const ch = raw[i];
        if (ch === "'" && !inDouble) inSingle = !inSingle;
        else if (ch === '"' && !inSingle) inDouble = !inDouble;
        else if (ch === "#" && !inSingle && !inDouble) {
            return raw.slice(0, i).trim();
        }
    }
    return raw.trim();
};

const unquote = (s: string): string => {
    const t = s.trim();
    if (
        (t.startsWith('"') && t.endsWith('"')) ||
        (t.startsWith("'") && t.endsWith("'"))
    ) {
        return t.slice(1, -1).trim();
    }
    return t;
};

export const parseStringList = (val: string): string[] | null => {
    const t = val.trim();
    if (!t || t === "[]" || t.toLowerCase() === "none") return [];
    let inner = t;
    if (t.startsWith("[") || t.endsWith("]")) {
        if (!t.startsWith("[") || !t.endsWith("]")) return null;
        inner = t.slice(1, -1).trim();
        if (!inner) return [];
    }
    const items: string[] = [];
    let cur = "";
    let inSingle = false;
    let inDouble = false;
    let parenDepth = 0;
    for (let i = 0; i < inner.length; i++) {
        const ch = inner[i];
        if (ch === "'" && !inDouble) {
            inSingle = !inSingle;
            cur += ch;
        } else if (ch === '"' && !inSingle) {
            inDouble = !inDouble;
            cur += ch;
        } else if (ch === "(" && !inSingle && !inDouble) {
            parenDepth++;
            cur += ch;
        } else if (ch === ")" && !inSingle && !inDouble) {
            parenDepth--;
            if (parenDepth < 0) return null;
            cur += ch;
        } else if (ch === "," && !inSingle && !inDouble && parenDepth === 0) {
            const clean = unquote(cur);
            if (clean) items.push(clean);
            cur = "";
        } else {
            cur += ch;
        }
    }
    if (inSingle || inDouble || parenDepth !== 0) return null;
    const tail = unquote(cur);
    if (tail) items.push(tail);
    return items;
};

/**
 * Parses the optional `# === AI === ... # === END AI ===` block inside
 * Solaris's private In-Game Notes (`GET /api/game/:gameId/notes`).
 *
 * Everything outside `# === AI === ... # === END AI ===` is ignored.
 * On syntax/validation errors inside the block, preserves `lastValid` (if any)
 * and surfaces human-readable warnings rather than throwing.
 */
export function parseNotesDirectives(
    notesText: string | null | undefined,
    lastValid?: NotesDirectives | null,
): NotesParseResult {
    if (!notesText) {
        return {
            ok: true,
            hasBlock: false,
            directives: defaultNotesDirectives(),
            warnings: [],
            fallbackUsed: false,
        };
    }

    const lines = notesText.split(/\r?\n/);
    const startIdx = lines.findIndex((l) => START_MARKER.test(l.trim()));
    if (startIdx < 0) {
        return {
            ok: true,
            hasBlock: false,
            directives: defaultNotesDirectives(),
            warnings: [],
            fallbackUsed: false,
        };
    }

    let endIdx = lines.length;
    for (let i = startIdx + 1; i < lines.length; i++) {
        if (END_MARKER.test(lines[i].trim())) {
            endIdx = i;
            break;
        }
    }

    const warnings: string[] = [];
    const parsed: NotesDirectives = defaultNotesDirectives();
    let fatalError = false;

    for (let lineNo = startIdx + 1; lineNo < endIdx; lineNo++) {
        const cleaned = stripInlineComment(lines[lineNo]);
        if (!cleaned) continue;

        const colon = cleaned.indexOf(":");
        if (colon <= 0) {
            warnings.push(
                `Invalid AI Notes line ${lineNo + 1}: '${cleaned}' (expected 'key: value').`,
            );
            fatalError = true;
            continue;
        }

        const key = cleaned.slice(0, colon).trim().toLowerCase();
        const rawVal = cleaned.slice(colon + 1).trim();

        switch (key) {
            case "mode": {
                const v = unquote(rawVal).toLowerCase() as OperatingMode;
                if (!VALID_MODES.has(v)) {
                    warnings.push(
                        `Invalid mode '${rawVal}' in AI Notes (expected paused | advisor | approval | autonomous | override).`,
                    );
                    fatalError = true;
                } else {
                    parsed.mode = v;
                }
                break;
            }
            case "cash_reserve":
            case "cashreserve": {
                const n = Number(unquote(rawVal));
                if (!Number.isFinite(n) || n < 0) {
                    warnings.push(
                        `Invalid cash_reserve '${rawVal}' in AI Notes (expected non-negative number).`,
                    );
                    fatalError = true;
                } else {
                    parsed.cashReserve = Math.floor(n);
                }
                break;
            }
            case "cash_floor":
            case "cashfloor": {
                const n = Number(unquote(rawVal));
                if (!Number.isFinite(n) || n < 0) {
                    warnings.push(
                        `Invalid cash_floor '${rawVal}' in AI Notes (expected non-negative number).`,
                    );
                    fatalError = true;
                } else {
                    parsed.cashFloor = Math.floor(n);
                }
                break;
            }
            case "specialist_reserve":
            case "specialistreserve": {
                const n = Number(unquote(rawVal));
                if (!Number.isFinite(n) || n < 0) {
                    warnings.push(
                        `Invalid specialist_reserve '${rawVal}' in AI Notes (expected non-negative number).`,
                    );
                    fatalError = true;
                } else {
                    parsed.specialistReserve = Math.floor(n);
                }
                break;
            }
            case "attack": {
                const list = parseStringList(rawVal);
                if (list == null) {
                    warnings.push(
                        `Invalid attack list '${rawVal}' in AI Notes (expected e.g. '[PlayerAlias]' or '[(PlayerAlias, 120)]').`,
                    );
                    fatalError = true;
                } else {
                    const normalized: string[] = [];
                    for (const item of list) {
                        const spec = parseAttackTargetSpec(item);
                        if (!spec) {
                            warnings.push(
                                `Invalid attack target '${item}' in AI Notes (expected 'PlayerAlias' or '(PlayerAlias, <tick>)').`,
                            );
                            fatalError = true;
                        } else {
                            normalized.push(
                                spec.startTick != null
                                    ? `${spec.target}@${spec.startTick}`
                                    : spec.target,
                            );
                        }
                    }
                    parsed.attack = normalized;
                }
                break;
            }
            case "truce": {
                const list = parseStringList(rawVal);
                if (list == null) {
                    warnings.push(
                        `Invalid truce list '${rawVal}' in AI Notes (expected e.g. '[PlayerAlias]' or '[(PlayerAlias, 120)]').`,
                    );
                    fatalError = true;
                } else {
                    const normalized: string[] = [];
                    for (const item of list) {
                        const spec = parseAttackTargetSpec(item);
                        if (!spec) {
                            warnings.push(
                                `Invalid truce target '${item}' in AI Notes (expected 'PlayerAlias' or '(PlayerAlias, <tick>)').`,
                            );
                            fatalError = true;
                        } else {
                            normalized.push(
                                spec.startTick != null
                                    ? `${spec.target}@${spec.startTick}`
                                    : spec.target,
                            );
                        }
                    }
                    parsed.truce = normalized;
                }
                break;
            }
            case "expect_tech":
            case "expecttech": {
                const list = parseStringList(rawVal);
                if (list == null) {
                    warnings.push(
                        `Invalid expect_tech list '${rawVal}' in AI Notes.`,
                    );
                    fatalError = true;
                } else {
                    const normalized: string[] = [];
                    for (const item of list) {
                        const t = item.toLowerCase();
                        if (!VALID_TECHS.has(t)) {
                            warnings.push(
                                `Unknown technology '${item}' in expect_tech.`,
                            );
                            fatalError = true;
                        } else {
                            normalized.push(t);
                        }
                    }
                    parsed.expectTech = normalized;
                }
                break;
            }
            case "neutral_border":
            case "neutralborder": {
                const v = unquote(rawVal).toLowerCase();
                let mapped: NeutralBorderPosture | null = null;
                if (v === "defend" || v === "deterrence") mapped = "defend";
                else if (v === "open" || v === "unfortified") mapped = "open";
                if (!mapped) {
                    warnings.push(
                        `Invalid neutral_border '${rawVal}' in AI Notes (expected defend | open).`,
                    );
                    fatalError = true;
                } else {
                    parsed.neutralBorder = mapped;
                }
                break;
            }
            case "auto_ready":
            case "autoready": {
                const v = unquote(rawVal).toLowerCase();
                if (v === "true" || v === "yes" || v === "on" || v === "1") {
                    parsed.autoReady = true;
                } else if (
                    v === "false" ||
                    v === "no" ||
                    v === "off" ||
                    v === "0"
                ) {
                    parsed.autoReady = false;
                } else {
                    warnings.push(
                        `Invalid auto_ready '${rawVal}' in AI Notes (expected true | false).`,
                    );
                    fatalError = true;
                }
                break;
            }
            default: {
                warnings.push(`Unknown directive key '${key}' in AI Notes.`);
                fatalError = true;
                break;
            }
        }
    }

    if (fatalError) {
        return {
            ok: false,
            hasBlock: true,
            directives: lastValid
                ? structuredClone(lastValid)
                : defaultNotesDirectives(),
            warnings,
            fallbackUsed: true,
        };
    }

    return {
        ok: true,
        hasBlock: true,
        directives: parsed,
        warnings,
        fallbackUsed: false,
    };
}

export interface DefaultNotesTemplateOptions {
    mode: OperatingMode;
    neutralBorderPosture: NeutralBorderPosture;
    cashReserveCredits: number;
    cashFloorCredits?: number;
    specialistReserveTokens?: number;
    autoReady?: boolean;
    attackOverrides?: string[];
    truceOverrides?: string[];
    expectTech?: string[];
}

const formatNotesListItem = (item: string): string => {
    const trimmed = item.trim();
    if (/[#,\[\]()'"]/.test(trimmed)) {
        return `"${trimmed.replace(/"/g, "'")}"`;
    }
    return trimmed;
};

const formatTargetList = (items?: string[]): string => {
    if (!items || items.length === 0) return "[]";
    const formatted: string[] = [];
    for (const raw of items) {
        const spec = parseAttackTargetSpec(raw);
        if (!spec) continue;
        const target = formatNotesListItem(spec.target);
        formatted.push(
            spec.startTick != null ? `(${target}, ${spec.startTick})` : target,
        );
    }
    return formatted.length > 0 ? `[${formatted.join(", ")}]` : "[]";
};

const formatTechList = (items?: string[]): string => {
    if (!items || items.length === 0) return "[]";
    const valid = items
        .map((s) => s.trim().toLowerCase())
        .filter((s) => VALID_TECHS.has(s));
    return valid.length > 0 ? `[${valid.join(", ")}]` : "[]";
};

/**
 * Formats a clean, self-documenting `# === AI === ... # === END AI ===` Notes
 * template populated with the active CLI instantiation defaults and `#`-comment
 * grammar/options reference. Intended to seed Solaris In-Game Notes once when
 * the player's Notes field is empty, and guaranteed to round-trip cleanly
 * through `parseNotesDirectives` with zero warnings and well under Solaris's
 * 5,000-character Notes limit.
 */
export function formatDefaultNotesTemplate(
    opts: DefaultNotesTemplateOptions,
): string {
    const mode = VALID_MODES.has(opts.mode) ? opts.mode : "advisor";
    const neutralBorder: NeutralBorderPosture =
        opts.neutralBorderPosture === "open" ? "open" : "defend";
    const cashReserve = Math.max(0, Math.floor(opts.cashReserveCredits ?? 0));
    const cashFloor = Math.max(0, Math.floor(opts.cashFloorCredits ?? 0));
    const specialistReserve = Math.max(
        0,
        Math.floor(opts.specialistReserveTokens ?? 0),
    );
    const autoReady = Boolean(opts.autoReady);
    const attackStr = formatTargetList(opts.attackOverrides);
    const truceStr = formatTargetList(opts.truceOverrides);
    const expectTechStr = formatTechList(opts.expectTech);

    return [
        "# === AI ===",
        `mode: ${mode}  # paused | advisor | approval | autonomous | override`,
        `neutral_border: ${neutralBorder}  # defend | open`,
        `cash_reserve: ${cashReserve}  # cycle-anchored credits kept for trades (>= 0)`,
        `cash_floor: ${cashFloor}  # hard credit floor kept even on Tick-19 Eco (>= 0)`,
        `specialist_reserve: ${specialistReserve}  # protected specialist tokens (>= 0)`,
        `auto_ready: ${autoReady}  # true | false (turn-based auto-ready)`,
        `attack: ${attackStr}  # [Alias, (Alias, <tick>)] or [Alias@<tick>]`,
        `truce: ${truceStr}  # [Alias, (Alias, <tick>)] non-aggression overrides`,
        `expect_tech: ${expectTechStr}  # [weapons, manufacturing, hyperspace, scanning, banking, terraforming, experimentation, specialists]`,
        "# === END AI ===",
        "",
        "# Seeded from Admiral CLI defaults because Notes was empty.",
        "# Edit any value inside the AI block above; lines outside it are ignored.",
    ].join("\n");
}

