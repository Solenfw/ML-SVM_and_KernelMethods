-- Hậu xử lý khi chuyển báo cáo LaTeX sang Markdown (pandoc --lua-filter).
-- Số thứ tự mục, định lý, hình, bảng, phương trình được lấy từ main.aux
-- (do LaTeX sinh ra khi chạy `make`), nên khớp với bản PDF.
traverse = "topdown"

local aux = {}
do
  local f = io.open("main.aux", "r")
  if f then
    for line in f:lines() do
      local key, num = line:match("^\\newlabel{([^}]+)}{{([^}]*)}")
      if key and not key:find("@") then aux[key] = num end
    end
    f:close()
  else
    io.stderr:write("md/filter.lua: không thấy main.aux, hãy chạy `make` trước\n")
  end
end

-- ---------------------------------------------------------------- công thức
-- \bm không được KaTeX/MathJax mặc định hỗ trợ; \label đổi thành \tag theo số trong PDF.
local function fix_math(s)
  s = s:gsub("\\bm{", "\\boldsymbol{")
  s = s:gsub("\\label(%b{})", function(b)
    local n = aux[b:sub(2, -2)]
    return n and ("\\tag{" .. n .. "}") or ""
  end)
  s = s:gsub("\\begin{equation%*?}", ""):gsub("\\end{equation%*?}", "")
  return s
end

function Math(m)
  m.text = fix_math(m.text)
  return m
end

-- ---------------------------------------------------------------- tham chiếu chéo
-- pandoc không đánh số; thay \ref / \eqref bằng số lấy từ main.aux.
function Link(l)
  local key, typ = l.attributes["reference"], l.attributes["reference-type"]
  if key and typ then
    local n = aux[key] or "?"
    return pandoc.Str(typ == "eqref" and ("(" .. n .. ")") or n)
  end
end

-- ---------------------------------------------------------------- đánh số mục
local sec, sub, thm, secnum = 0, 0, 0, ""

function Header(h)
  if h.classes:includes("unnumbered") or h.level > 2 then return nil end
  local num = aux[h.identifier]
  local label
  if h.level == 1 then
    if num then secnum = num; sec = tonumber(num) or sec else sec = sec + 1; secnum = tostring(sec) end
    sub, thm = 0, 0
    label = secnum
  else
    sub = num and (tonumber(num:match("%.(%d+)$")) or sub + 1) or sub + 1
    label = num or (secnum .. "." .. sub)
  end
  h.content:insert(1, pandoc.Space())
  h.content:insert(1, pandoc.Str(label))
  return h
end

-- ---------------------------------------------------------------- đánh số định lý
-- LaTeX đánh số theo mục, dùng chung một bộ đếm (Định lý 2.5, Nhận xét 2.6, ...).
local thm_names = { "Định lý", "Mệnh đề", "Bổ đề", "Hệ quả", "Định nghĩa", "Ví dụ", "Nhận xét" }

function Para(p)
  local first = p.content[1]
  if first and (first.t == "Strong" or first.t == "Emph") then
    local txt = pandoc.utils.stringify(first)
    for _, name in ipairs(thm_names) do
      if txt:match("^" .. name .. " %d+$") then
        thm = thm + 1
        p.content[1] = pandoc.Strong { pandoc.Str(name .. " " .. secnum .. "." .. thm) }
        return p
      end
    end
  end
end

-- ---------------------------------------------------------------- hình và bảng
local function fix_image(img)
  local name = img.src:gsub("^figures/", ""):gsub("%.pdf$", ".png")
  img.src = "figures/" .. name
  img.attributes = {}
  return img
end

local function caption_para(word, id, caption)
  local inl = pandoc.utils.blocks_to_inlines(caption.long)
  local n = aux[id]
  if n then
    inl:insert(1, pandoc.Space())
    inl:insert(1, pandoc.Strong { pandoc.Str(word .. " " .. n .. ":") })
  end
  return pandoc.Para(inl)
end

local inline_fixes = { Math = Math, Link = Link }

-- Hình: ảnh thường + một đoạn chú thích bên dưới (Markdown không có figure riêng).
function Figure(f)
  local out = f.content:walk { Image = fix_image }
  out:insert(caption_para("Hình", f.identifier, f.caption):walk(inline_fixes))
  return out, false
end

-- pandoc gắn \label của bảng vào khối div bao quanh; chuyển id xuống bảng bên trong.
function Div(d)
  if d.identifier:match("^tab:") then
    d.content = d.content:walk { Table = function(t) t.identifier = d.identifier; return t end }
    return d
  end
end

-- Markdown không có ô gộp: tách ô gộp thành ô thường + ô trống, và ghép hàng tiêu đề nhóm
-- (ví dụ "SMO", "DCD" phủ nhiều cột) vào tên từng cột bên dưới ("SMO: Thời gian (s)").
local function expand_spans(row)
  local cells = pandoc.List()
  for _, c in ipairs(row.cells) do
    local n = c.col_span or 1
    c.col_span = 1
    cells:insert(c)
    for _ = 2, n do cells:insert(pandoc.Cell({})) end
  end
  row.cells = cells
end

-- Nếu rows[1] là hàng nhóm (có ô gộp) thì ghép tên nhóm vào rows[2] và bỏ rows[1].
local function merge_group_row(rows)
  if #rows < 2 then return false end
  local groups, spanned = {}, false
  for _, c in ipairs(rows[1].cells) do
    local txt = pandoc.utils.stringify(c.contents)
    for _ = 1, (c.col_span or 1) do table.insert(groups, txt) end
    spanned = spanned or (c.col_span or 1) > 1
  end
  if not spanned then return false end
  for i, c in ipairs(rows[2].cells) do
    if groups[i] and groups[i] ~= "" then
      local inl = pandoc.utils.blocks_to_inlines(c.contents)
      inl:insert(1, pandoc.Space())
      inl:insert(1, pandoc.Str(groups[i] .. ":"))
      c.contents = pandoc.Blocks { pandoc.Plain(inl) }
    end
  end
  rows:remove(1)
  return true
end

local function flatten_table(t)
  if not merge_group_row(t.head.rows) and #t.head.rows == 0 and #t.bodies > 0 then
    -- pandoc đôi khi đặt cả hai hàng tiêu đề vào thân bảng: ghép rồi chuyển lên đầu bảng.
    local body = t.bodies[1].body
    if merge_group_row(body) then
      t.head.rows:insert(body[1])
      body:remove(1)
    end
  end
  for _, r in ipairs(t.head.rows) do expand_spans(r) end
  for _, b in ipairs(t.bodies) do
    for _, r in ipairs(b.body) do expand_spans(r) end
  end
  return t
end

-- Bảng: chú thích đặt thành một đoạn ngay trên bảng.
function Table(t)
  t = flatten_table(t):walk(inline_fixes)
  if #t.caption.long == 0 then return t, false end
  local cap = caption_para("Bảng", t.identifier, t.caption)
  t.caption = pandoc.Caption()
  return { cap, t }, false
end

-- Lượt 2: bỏ cú pháp thuộc tính/div của pandoc mà GitHub và VS Code hiển thị nguyên văn.
local cleanup = {
  Div = function(d) return d.content end,
  Span = function(s) return s.content end,
  Header = function(h) h.attr = pandoc.Attr(); return h end,
}

return {
  { traverse = "topdown", Math = Math, Link = Link, Header = Header, Para = Para,
    Figure = Figure, Div = Div, Table = Table },
  cleanup,
}
