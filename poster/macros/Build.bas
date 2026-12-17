' Term-project poster builder (LibreOffice Impress, A1 portrait class template).
' Builds version A (little text) and version B (moderate text) from poster_text/ and figures/.
Const FONT = "Noto Sans CJK KR"
Const NAVY = &H263753
Const BAR = &H343A46
Const ACC = &H1F4E9C
Const GRAY = &H555555
Const TXT = &H222222

Const PAGEB = 80300          ' bottom of the body area (footer band starts at 81200)
Const TOPY = 7000            ' top of the body area
Const LX = 2300
Const RX = 30800
Const CW = 26300             ' column width
Const PAD = 900              ' inner padding of a section box
Const GAPS = 900             ' gap between sections

Dim gRoot As String
Dim oDoc As Object
Dim oPage As Object
Dim gBody As Double
Dim MVX() As Double, MVY() As Double, MVZ() As Double
Dim MF() As Long        ' MF(i, 0..3), index 3 = -1 for triangles
Dim MNV As Long, MNF As Long
Dim gTopY As Long

Sub Log(m As String)
	Dim n As Integer
	n = FreeFile
	Open Environ("HOME") & "/build.log" For Append As #n
	Print #n, m
	Close #n
End Sub

Function ReadText(rel As String) As String
	Dim sfa As Object, ins As Object, tis As Object, s As String, ln As String
	sfa = createUnoService("com.sun.star.ucb.SimpleFileAccess")
	ins = sfa.openFileRead(gRoot & rel)
	tis = createUnoService("com.sun.star.io.TextInputStream")
	tis.setInputStream(ins)
	tis.setEncoding("UTF-8")
	s = ""
	Do While Not tis.isEOF()
		ln = tis.readLine()
		If ln <> "" Then
			If s = "" Then
				s = ln
			Else
				s = s & Chr(10) & ln
			End If
		End If
	Loop
	ins.closeInput()
	ReadText = s
End Function

Function Pt(x As Long, y As Long) As Object
	Dim p As New com.sun.star.awt.Point
	p.X = x : p.Y = y
	Pt = p
End Function

Function Sz(w As Long, h As Long) As Object
	Dim s As New com.sun.star.awt.Size
	s.Width = w : s.Height = h
	Sz = s
End Function

Function MkRect(x As Long, y As Long, w As Long, h As Long, fill As Long, lc As Long, lw As Long, radius As Long) As Object
	Dim s As Object
	s = oDoc.createInstance("com.sun.star.drawing.RectangleShape")
	oPage.add(s)
	s.Position = Pt(x, y)
	s.Size = Sz(w, h)
	If fill < 0 Then
		s.FillStyle = com.sun.star.drawing.FillStyle.NONE
	Else
		s.FillStyle = com.sun.star.drawing.FillStyle.SOLID
		s.FillColor = fill
	End If
	If lc < 0 Then
		s.LineStyle = com.sun.star.drawing.LineStyle.NONE
	Else
		s.LineStyle = com.sun.star.drawing.LineStyle.SOLID
		s.LineColor = lc
		s.LineWidth = lw
	End If
	s.CornerRadius = radius
	MkRect = s
End Function

Sub StyleRange(c As Object, size As Double, bold As Boolean, color As Long, align As Integer, after As Long)
	c.CharFontName = FONT
	c.CharFontNameAsian = FONT
	c.CharHeight = size
	c.CharHeightAsian = size
	c.CharColor = color
	If bold Then
		c.CharWeight = com.sun.star.awt.FontWeight.BOLD
		c.CharWeightAsian = com.sun.star.awt.FontWeight.BOLD
	Else
		c.CharWeight = com.sun.star.awt.FontWeight.NORMAL
		c.CharWeightAsian = com.sun.star.awt.FontWeight.NORMAL
	End If
	c.ParaAdjust = align
	c.ParaBottomMargin = after
	Dim ls As New com.sun.star.style.LineSpacing
	ls.Mode = 0 : ls.Height = 125
	c.ParaLineSpacing = ls
	On Error Resume Next
	c.ParaIsCharacterDistance = False
End Sub

' text box of width w at (x, y), grows downwards; returns the shape (read .Size.Height)
Function TB(x As Long, y As Long, w As Long, t As String, size As Double, bold As Boolean, color As Long, align As Integer, after As Long) As Object
	Dim s As Object, c As Object
	s = oDoc.createInstance("com.sun.star.drawing.TextShape")
	oPage.add(s)
	s.Position = Pt(x, y)
	s.Size = Sz(w, 1000)
	s.TextAutoGrowWidth = False
	s.TextAutoGrowHeight = True
	s.TextLeftDistance = 0 : s.TextRightDistance = 0 : s.TextUpperDistance = 0 : s.TextLowerDistance = 0
	s.TextVerticalAdjust = com.sun.star.drawing.TextVerticalAdjust.TOP
	s.String = t
	c = s.Text.createTextCursor()
	c.gotoStart(False)
	c.gotoEnd(True)
	StyleRange(c, size, bold, color, align, after)
	FixLatin(s)
	TB = s
End Function

' Noto Sans CJK has no Latin Extended-A (Ď, š, ż ...): set those characters in Liberation Sans
Sub FixLatin(s As Object)
	Dim t As String, i As Long, k As Long, c As Object
	t = s.String
	For i = 1 To Len(t)
		k = Asc(Mid(t, i, 1))
		If k < 0 Then k = k + 65536
		If k >= &H100 And k <= &H17F Then
			c = s.Text.createTextCursor()
			c.gotoStart(False)
			c.goRight(i - 1, False)
			c.goRight(1, True)
			c.CharFontName = "Liberation Sans"
		End If
	Next
End Sub

' bold first words up to the first ". " of every paragraph (method paragraphs "자료. ...")


' image with a small source line under it; returns total height

' section: navy bar with title, white box below; returns the box (caller sets final height)



' vertical flow chart from poster_text/flow.txt ("title|detail" per line); returns bottom y


' horizontal flow chart, titles only; returns bottom y

' skippable-share table (rows tolerance, columns allowed wrong-decision rate), cell colour by value



' ---------------------------------------------------------------- version B (moderate text)

' ---------------------------------------------------------------- version A (little text)

Sub Main
	On Error GoTo Fail
	gRoot = "file:///path/to/asteroid-ellipsoid-delta/"
	Log("build start")
	PrepTemplate()
	Dim p2 As Object
	p2 = oDoc.duplicate(oPage)
	BuildV3("poster_text/v4/", "B", 14)
	oDoc.DrawPages.remove(p2)
	PlainFillAll()
	SaveAll("poster_v4")
	Log("pipeline done")
	StarDesktop.terminate()
	Exit Sub
Fail:
	Log("ERROR " & Err & " line " & Erl & " " & Error$)
	StarDesktop.terminate()
End Sub

' ================================================================ layout v2 (hero figure)
Const NAVYD = &H0B2A5B
Const LBLUE = &H7FA7D9
Const PALE = &HF2F5FA







' ---------------------------------------------------------------- v2 builder (isB: moderate text)

' ================================================================ figure 2 (concept figure)
Const F_BLUE = &H1F4E9C
Const F_LIGHT = &H9DB9E0
Const F_NAVY = &H263753
Const F_GRAYL = &HB8BFCB
Const F_RED = &HC0392B
Const F_ARROW = &H5B7FB8

Sub GradFill(s As Object, c1 As Long, c2 As Long, ang As Integer)
	Dim g As New com.sun.star.awt.Gradient
	g.Style = com.sun.star.awt.GradientStyle.LINEAR
	g.StartColor = c1 : g.EndColor = c2
	g.Angle = ang : g.Border = 0 : g.XOffset = 50 : g.YOffset = 50
	g.StartIntensity = 100 : g.EndIntensity = 100 : g.StepCount = 0
	s.FillStyle = com.sun.star.drawing.FillStyle.GRADIENT
	s.FillGradient = g
End Sub

Function Ell(cx As Long, cy As Long, w As Long, h As Long) As Object
	Dim s As Object
	s = oDoc.createInstance("com.sun.star.drawing.EllipseShape")
	oPage.add(s)
	s.Position = Pt(cx - w / 2, cy - h / 2)
	s.Size = Sz(w, h)
	s.FillStyle = com.sun.star.drawing.FillStyle.SOLID
	s.FillColor = &HFFFFFF
	Ell = s
End Function

Sub NoFill(s As Object)
	s.FillStyle = com.sun.star.drawing.FillStyle.NONE
End Sub

Sub LineCol(s As Object, c As Long, lw As Long)
	s.LineStyle = com.sun.star.drawing.LineStyle.SOLID
	s.LineColor = c : s.LineWidth = lw
End Sub

Sub Dashed(s As Object)
	Dim d As New com.sun.star.drawing.LineDash
	d.Style = com.sun.star.drawing.DashStyle.RECT
	d.Dots = 0 : d.Dashes = 1 : d.DashLen = 250 : d.Distance = 180
	s.LineStyle = com.sun.star.drawing.LineStyle.DASH
	s.LineDash = d
End Sub

Function Poly(xs, ys, closed As Boolean) As Object
	Dim s As Object, i As Integer, n As Integer
	n = UBound(xs)
	If closed Then
		s = oDoc.createInstance("com.sun.star.drawing.PolyPolygonShape")
	Else
		s = oDoc.createInstance("com.sun.star.drawing.PolyLineShape")
	End If
	oPage.add(s)
	If closed Then s.FillStyle = com.sun.star.drawing.FillStyle.SOLID
	Dim pts(n) As New com.sun.star.awt.Point
	For i = 0 To n
		pts(i).X = xs(i) : pts(i).Y = ys(i)
	Next
	s.PolyPolygon = Array(pts())
	Poly = s
End Function


' triaxial ellipsoid: shaded body, equator, spin axis

' faceted convex body: perturbed polygon, gradient, facet lines to an off-centre point

' sky sphere with two spin-axis directions and the angle between them

' small glyph for the learned model: decision tree + neural net

' sparse photometry: random dots in four survey colours along a time axis

' folded light curve sketch: dots with scatter and a model curve, no axes labels

' predicted distribution of |Δ|: half-normal of width sig, shaded below tau, red tau line


' ================================================================ figure: pipeline (portrait-ish, data-driven)
Const P_INK = &H2B2B2B
Const P_ARR = &H8A8F98
Const C_GROUND = &H8C8C8C
Const C_ATLAS = &HE08A3C
Const C_GAIA = &H7B5EA7
Const C_TESS = &H2A9D8F
Const C_GBT = &H3C8D5A
Const C_MLP = &H7A5BA6

Function Dot(cx As Long, cy As Long, d As Long, c As Long) As Object
	Dim s As Object
	s = Ell(cx, cy, d, d)
	s.FillColor = c
	s.LineStyle = com.sun.star.drawing.LineStyle.NONE
	Dot = s
End Function




' scatter from a CSV: column 0 = x, columns 1.. = series; every k-th row
Sub CsvScatter(rel As String, x As Long, y As Long, w As Long, h As Long, x0 As Double, x1 As Double, y0 As Double, y1 As Double, cols, d As Long, k As Integer, skipCol As Integer)
	Dim lines, i As Long, f, j As Integer, v As Double, u As Double
	lines = Split(ReadText(rel), Chr(10))
	For i = 1 To UBound(lines) Step k
		f = Split(lines(i), ",")
		u = Val(f(0))
		If u > x1 Then GoTo nextrow
		For j = 1 To UBound(f)
			If j <> skipCol And Trim(f(j)) <> "" Then
				v = Val(f(j))
				Dot(x + w * (u - x0) / (x1 - x0), y + h - h * (v - y0) / (y1 - y0), d, cols(j - 1))
			End If
		Next
nextrow:
	Next
End Sub

Sub CsvLine(rel As String, col As Integer, x As Long, y As Long, w As Long, h As Long, x0 As Double, x1 As Double, y0 As Double, y1 As Double, c As Long)
	Dim lines, i As Long, f, n As Long
	lines = Split(ReadText(rel), Chr(10))
	Dim xs(UBound(lines)) As Long, ys(UBound(lines)) As Long
	n = -1
	For i = 1 To UBound(lines)
		f = Split(lines(i), ",")
		If UBound(f) >= col And Val(f(0)) <= x1 Then
			If Trim(f(col)) <> "" Then
				n = n + 1
				xs(n) = x + w * (Val(f(0)) - x0) / (x1 - x0)
				ys(n) = y + h - h * (Val(f(col)) - y0) / (y1 - y0)
			End If
		End If
	Next
	ReDim Preserve xs(n) : ReDim Preserve ys(n)
	Dim s As Object
	s = Poly(xs, ys, False)
	LineCol(s, c, 70)
End Sub

Sub Axes(x As Long, y As Long, w As Long, h As Long)
	Dim s As Object
	s = Poly(Array(x, x, x + w), Array(y, y + h, y + h), False)
	LineCol(s, &HB0B4BA, 35)
End Sub

' stone-coloured triaxial ellipsoid with equator and spin axis

' bumpy (deformed) body over a dashed ellipsoid outline

' sky disk with grid and a concentrated chi-square minimum




' histogram of |Δ| with the part below tau highlighted


' ================================================================ pipeline, Nature Communications style
Const K_INK = &H1A1A1A
Const K_RED = &HD62728

Sub KLine(x1 As Long, y1 As Long, x2 As Long, y2 As Long, lw As Long, arrow As Boolean)
	Dim s As Object
	s = Poly(Array(x1, x2), Array(y1, y2), False)
	LineCol(s, K_INK, lw)
	If arrow Then
		s.LineEndName = "Arrow" : s.LineEndWidth = 300
	End If
End Sub

Function KT(x As Long, y As Long, w As Long, t As String, size As Double, bold As Boolean, align As Integer) As Object
	KT = TB(x, y, w, t, size, bold, K_INK, align, 0)
End Function

Sub Letter(x As Long, y As Long, t As String)
	Dim s As Object
	s = TB(x, y, 1200, t, 24, True, K_INK, 0, 0)
End Sub

' framed axes with ticks; ticks given in data units with labels
Sub KAxes(x As Long, y As Long, w As Long, h As Long, x0 As Double, x1 As Double, y0 As Double, y1 As Double, xt, xl, yt, yl, xlab As String, ylab As String)
	Dim s As Object, i As Integer, px As Long, py As Long, t As Object
	s = MkRect(x, y, w, h, -1, K_INK, 22, 0)
	For i = 0 To UBound(xt)
		px = x + w * (xt(i) - x0) / (x1 - x0)
		KLine(px, y + h, px, y + h - 180, 20, False)
		t = KT(px - 1200, y + h + 80, 2400, xl(i), 14, False, 3)
	Next
	For i = 0 To UBound(yt)
		py = y + h - h * (yt(i) - y0) / (y1 - y0)
		KLine(x, py, x + 180, py, 20, False)
		t = KT(x - 2100, py - 330, 1950, yl(i), 14, False, 2)
	Next
	t = KT(x - 1000, y + h + 700, w + 2000, xlab, 16, False, 3)
	t = KT(x - 3000, y + h / 2 - 1000, 5200, ylab, 16, False, 3)
	t.RotateAngle = 9000
	t.Position = Pt(x - IIf(UBound(yt) >= 0, 3300, 1300), y + h / 2 + t.Size.Width / 2)
End Sub

Sub Gray3D(s As Object)
	GradFill(s, &HE8E8E8, &H8C8C8C, 315)
	LineCol(s, &H5A5A5A, 18)
End Sub

' XYZ body axes like shape-model figures
Sub XYZ(cx As Long, cy As Long, rx As Long, ry As Long)
	Dim t As Object
	KLine(cx, cy - ry, cx, cy - ry - 1100, 22, False)
	t = KT(cx - 600, cy - ry - 1950, 1200, "Z", 15, False, 3)
	KLine(cx + rx, cy, cx + rx + 900, cy, 22, False)
	t = KT(cx + rx + 950, cy - 380, 1000, "X", 15, False, 0)
End Sub

Sub KEllipsoid(cx As Long, cy As Long, rx As Long, ry As Long)
	Dim s As Object
	s = Ell(cx, cy, 2 * rx, 2 * ry)
	Gray3D(s)
	XYZ(cx, cy, rx, ry)
End Sub

Sub KBumpy(cx As Long, cy As Long, rx As Long, ry As Long)
	Dim s As Object, k As Integer, n As Integer, a As Double, rr As Double
	n = 90
	Dim xs(n - 1) As Long, ys(n - 1) As Long
	For k = 0 To n - 1
		a = 2 * 3.14159265 * k / n
		rr = 0.94 + 0.06 * Sin(3 * a + 0.4) + 0.04 * Cos(5 * a) + 0.02 * Sin(8 * a + 1.1)
		xs(k) = cx + rx * rr * Cos(a)
		ys(k) = cy + ry * rr * Sin(a)
	Next
	s = Poly(xs, ys, True)
	Gray3D(s)
	s = Ell(cx, cy, 2 * rx, 2 * ry)
	NoFill(s) : LineCol(s, K_INK, 18) : Dashed(s)
	XYZ(cx, cy, rx, ry)
End Sub

Sub KSky(cx As Long, cy As Long, r As Long)
	Dim s As Object, i As Integer
	s = Ell(cx, cy, 2 * r, 2 * r)
	s.FillColor = &HFFFFFF : LineCol(s, K_INK, 22)
	Dim mw
	mw = Array(0.35, 0.72)
	For i = 0 To 1
		s = Ell(cx, cy, 2 * r * mw(i), 2 * r)
		NoFill(s) : LineCol(s, &HC8C8C8, 15)
	Next
	Dim py, hw As Long
	py = Array(-0.5, 0, 0.5)
	For i = 0 To 2
		hw = r * Sqr(1 - py(i) ^ 2)
		s = Poly(Array(cx - hw, cx + hw), Array(cy + r * py(i), cy + r * py(i)), False)
		LineCol(s, &HC8C8C8, 15)
	Next
	Dim sz, cc
	sz = Array(1.0, 0.74, 0.5, 0.3, 0.15)
	cc = Array(&HFEE0D2, &HFCA588, &HFB6A4A, &HDE2D26, &HA50F15)
	For i = 0 To 4
		s = Ell(cx + r * 0.22, cy - r * 0.36, r * sz(i) * 0.9, r * sz(i) * 0.7)
		s.FillColor = cc(i) : s.LineStyle = com.sun.star.drawing.LineStyle.NONE
	Next
	' small colour bar
	For i = 0 To 4
		s = MkRect(cx + r + 500, cy + r - 450 * (i + 1), 300, 450, cc(i), -1, 0, 0)
	Next
	s = MkRect(cx + r + 500, cy + r - 2250, 300, 2250, -1, K_INK, 12, 0)
	Dim t As Object
	t = KT(cx + r + 900, cy + r - 2500, 3000, "낮은 χ²", 13, False, 0)
	t = KT(cx + r + 900, cy + r - 450, 3000, "높은 χ²", 13, False, 0)
End Sub

Sub KTree(x As Long, y As Long, w As Long, h As Long, shape As Integer)
	Dim d As Long, rx As Long, lx As Long, rr As Long, k As Integer, sp, lf, s As Object
	sp = Array(0.5, 0.36, 0.64)
	lf = Array(0.04, 0.4, 0.6, 0.96)
	d = 300
	rx = x + w * sp(shape) : lx = x + w * 0.22 : rr = x + w * 0.78
	KLine(rx, y, lx, y + h / 2, 15, False) : KLine(rx, y, rr, y + h / 2, 15, False)
	For k = 0 To 3
		KLine(IIf(k < 2, lx, rr), y + h / 2, x + w * lf(k), y + h, 15, False)
	Next
	For k = 0 To 2
		s = Ell(IIf(k = 0, rx, IIf(k = 1, lx, rr)), y + IIf(k = 0, 0, h / 2), d, d)
		s.FillColor = &HFFFFFF : LineCol(s, K_INK, 18)
	Next
	For k = 0 To 3
		s = Ell(x + w * lf(k), y + h, d, d)
		s.FillColor = &H9E9E9E : LineCol(s, K_INK, 18)
	Next
End Sub

Sub KNet(cx As Long, cy As Long, w As Long, h As Long)
	Dim nl, k As Integer, i As Integer, j As Integer, s As Object
	nl = Array(4, 5, 5, 3)
	Dim px(3, 4) As Long, py(3, 4) As Long
	For k = 0 To 3
		For i = 0 To nl(k) - 1
			px(k, i) = cx - w / 2 + w * k / 3
			py(k, i) = cy + (i - (nl(k) - 1) / 2) * h / 4.5
		Next
	Next
	For k = 0 To 2
		For i = 0 To nl(k) - 1
			For j = 0 To nl(k + 1) - 1
				s = Poly(Array(px(k, i), px(k + 1, j)), Array(py(k, i), py(k + 1, j)), False)
				LineCol(s, &HBDBDBD, 10)
			Next
		Next
	Next
	For k = 0 To 3
		For i = 0 To nl(k) - 1
			s = Ell(px(k, i), py(k, i), 340, 340)
			s.FillColor = IIf(k = 3, &H9E9E9E, &HFFFFFF) : LineCol(s, K_INK, 18)
		Next
	Next
End Sub

Sub KDensity(x As Long, y As Long, w As Long, h As Long)
	Dim i As Integer, n As Integer, u As Double, s As Object, m As Integer, sg As Double, tauf As Double
	n = 120 : sg = 0.15 : tauf = 0.4
	Dim xs(n) As Long, ys(n) As Long, fv(n) As Double, fmax As Double
	fmax = 0
	For i = 0 To n
		u = i / n
		fv(i) = 0.8 * (u / sg ^ 2) * Exp(-0.5 * (u / sg) ^ 2) + 0.2 * (u / 0.4 ^ 2) * Exp(-0.5 * (u / 0.4) ^ 2)
		If fv(i) > fmax Then fmax = fv(i)
	Next
	For i = 0 To n
		xs(i) = x + w * i / n : ys(i) = y + h - h * 0.85 * fv(i) / fmax
	Next
	m = Int(tauf * n)
	Dim ax(m + 2) As Long, ay(m + 2) As Long
	ax(0) = x : ay(0) = y + h
	For i = 0 To m
		ax(i + 1) = xs(i) : ay(i + 1) = ys(i)
	Next
	ax(m + 2) = xs(m) : ay(m + 2) = y + h
	s = Poly(ax, ay, True)
	s.FillColor = &HD9D9D9 : s.LineStyle = com.sun.star.drawing.LineStyle.NONE
	s = Poly(xs, ys, False)
	LineCol(s, K_INK, 35)
	s = Poly(Array(xs(m), xs(m)), Array(y, y + h), False)
	LineCol(s, K_RED, 25) : Dashed(s)
	Dim t As Object
	KAxes(x, y, w, h, 0, 1, 0, 1, Array(tauf), Array("τ"), Array(), Array(), "|Δ|", "확률 밀도")
End Sub

' place a rendered shape (transparent PNG, aspect h/w) centred at (cx, cy) with width w; returns top y
Function ShapeImg(rel As String, cx As Long, cy As Long, w As Long, asp As Double) As Long
	Dim h As Long
	h = w * asp
	ImgWH(rel, cx - w / 2, cy - h / 2, w, h)
	ShapeImg = cy - h / 2
End Function

Sub DeltaSky(cx As Long, cy As Long, r As Long)
	Dim s As Object, t As Object, a1 As Double, a2 As Double
	s = Ell(cx, cy, 2 * r, 2 * r)
	s.FillColor = &HFFFFFF : LineCol(s, K_INK, 22)
	s = Ell(cx, cy, 2 * r, 2 * r * 0.32)
	NoFill(s) : LineCol(s, &HC8C8C8, 15) : Dashed(s)
	s = Ell(cx, cy, 2 * r * 0.45, 2 * r)
	NoFill(s) : LineCol(s, &HC8C8C8, 15)
	a1 = 1.25 : a2 = 1.75
	s = Poly(Array(cx, cx + r * 0.9 * Cos(a1)), Array(cy, cy - r * 0.9 * Sin(a1)), False)
	LineCol(s, &H8C8C8C, 40) : s.LineEndName = "Arrow" : s.LineEndWidth = 330
	s = Poly(Array(cx, cx + r * 0.9 * Cos(a2)), Array(cy, cy - r * 0.9 * Sin(a2)), False)
	LineCol(s, K_INK, 40) : s.LineEndName = "Arrow" : s.LineEndWidth = 330
	s = Ell(cx, cy, r * 1.1, r * 1.1)
	s.CircleKind = com.sun.star.drawing.CircleKind.ARC
	s.CircleStartAngle = CLng(a1 * 18000 / 3.14159265)
	s.CircleEndAngle = CLng(a2 * 18000 / 3.14159265)
	NoFill(s) : LineCol(s, K_RED, 30)
	t = TB(cx + r * 0.3, cy - r * 0.7, 1200, "Δ", 16, False, K_RED, 0, 0)
	t = KT(cx + r * 0.9 * Cos(a1) + 150, cy - r * 0.9 * Sin(a1) + 150, 2600, "타원체", 12, False, 0)
	t.CharColor = &H6E6E6E
	t = KT(cx + r * 0.9 * Cos(a2) - 2750, cy - r * 0.9 * Sin(a2) + 150, 2600, "볼록", 12, False, 2)
End Sub

Sub DrawPipeline(dx As Long, dy As Long)
	Dim n0 As Long, q As Long, sh As Object, ps As Object
	n0 = oPage.Count
	Dim t As Object, s As Object, sc As Double
	Const MY = 13000
	' ---- a, b, c  what Δ is (learning target)
	Letter(200, 0, "a")
	BodyAxis(3700, ShapeImg("figures/poster_lo/shape_ellipsoid.png", 3700, 4700, 6200, 1362 / 3140) - 100, "자전축")
	t = KT(200, 7300, 7000, "타원체 해", 14, False, 3)
	Letter(7300, 0, "b")
	BodyAxis(10900, ShapeImg("figures/poster_lo/shape_convex.png", 10900, 4700, 6400, 1426 / 2936) - 100, "자전축")
	t = KT(7300, 7300, 7200, "볼록 해 (DH2026)", 14, False, 3)
	Letter(14600, 0, "c")
	DeltaSky(18100, 4300, 2500)
	t = KT(14600, 7300, 7000, "극 방향의 차이 Δ", 14, False, 3)
	' ---- d  sparse photometry (real data, 9327)
	Dim PY0 As Long, PH As Long
	PY0 = 12900 : PH = 6000
	Letter(200, 9600, "d")
	KAxes(3700, PY0, 6600, PH, 0, 9.4, -1.2, 1.25, Array(0, 3, 6, 9), Array("0", "3", "6", "9"), Array(-1, 0, 1), Array("−1", "0", "1"), "시간 (년)", "상대 밝기")
	CsvScatter("figures/poster_data/obs_X.csv", 3700, PY0, 6600, PH, 0, 9.4, -1.2, 1.25, Array(&HA0A0A0, &HE08A3C, &H7B5EA7, &H2A9D8F), 110, 1, 0)
	Dim ln, lc, k As Integer
	ln = Array("지상 관측", "ATLAS", "Gaia", "TESS")
	lc = Array(&HA0A0A0, &HE08A3C, &H7B5EA7, &H2A9D8F)
	For k = 0 To 3
		Dot(3900 + (k Mod 2) * 3300, 11200 + (k \ 2) * 750, 280, lc(k))
		t = KT(4150 + (k Mod 2) * 3300, 10830 + (k \ 2) * 750, 3000, ln(k), 13, False, 0)
	Next
	KLine(10600, PY0 + PH / 2, 13100, PY0 + PH / 2, 22, True)
	t = KT(10100, PY0 + PH / 2 - 1150, 3200, "주기 탐색", 14, False, 3)
	' ---- e  ellipsoid inversion
	Letter(13300, 9600, "e")
	KAxes(16400, PY0, 4900, PH, 0, 1, -0.8, 0.6, Array(0, 0.5, 1), Array("0", "0.5", "1"), Array(-0.5, 0, 0.5), Array("−0.5", "0", "0.5"), "자전 위상", "상대 밝기")
	CsvScatter("figures/poster_data/fold_X.csv", 16400, PY0, 4900, PH, 0, 1, -0.8, 0.6, Array(&H6E6E6E, 0), 80, 2, 2)
	CsvLine("figures/poster_data/fold_X.csv", 2, 16400, PY0, 4900, PH, 0, 1, -0.8, 0.6, K_RED)
	' ---- fan to features
	Dim fy
	fy = Array(4300, MY, 21700)
	KLine(21600, PY0 + PH / 2, 22600, PY0 + PH / 2, 22, False)
	KLine(22600, fy(0), 22600, fy(2), 22, False)
	For i = 0 To 2
		KLine(22600, fy(i), 23900, fy(i), 22, True)
	Next
	' ---- c  solution parameters
	Letter(23700, 300, "f")
	BodyAxis(27600, ShapeImg("figures/poster_lo/shape_ellipsoid_f.png", 27600, fy(0) + 300, 6000, 1362 / 3140) - 100, "자전축")
	t = KT(23800, fy(0) + 2100, 8000, "P, λ, β, a/b, b/c, χ²", 14, False, 3)
	' ---- d  pole chi-square map
	Letter(23700, 9200, "g")
	KSky(27300, fy(1), 2800)
	' ---- e  intermediate model
	Letter(23700, 18300, "h")
	ShapeImg("figures/poster_lo/shape_deformed.png", 27600, fy(2) + 200, 6000, 1118 / 2867)
	t = KT(23800, fy(2) + 2150, 8000, "타원체 + 저차 변형", 14, False, 3)
	' ---- bus to models
	For i = 0 To 2
		KLine(32800, fy(i), 33600, fy(i), 22, False)
	Next
	KLine(33600, fy(0), 33600, fy(2), 22, False)
	KLine(33600, 8000, 34600, 8000, 22, True)
	KLine(33600, 18000, 34600, 18000, 22, True)
	' ---- f  GBT
	Letter(34500, 4500, "i")
	KTree(35000, 6500, 1700, 2400, 0)
	KTree(37000, 6500, 1700, 2400, 1)
	t = KT(38700, 6900, 1000, "⋯", 18, False, 3)
	KTree(39700, 6500, 1700, 2400, 2)
	t = KT(34800, 9500, 6800, "그래디언트 부스팅", 14, False, 3)
	' ---- g  MLP
	Letter(34500, 14300, "j")
	KNet(38200, 18000, 5000, 3400)
	t = KT(34800, 20600, 6800, "인공신경망", 14, False, 3)
	' ---- average
	KLine(41800, 8000, 42600, 8000, 22, False)
	KLine(41800, 18000, 42600, 18000, 22, False)
	KLine(42600, 8000, 42600, 18000, 22, False)
	KLine(42600, MY, 44000, MY, 22, True)
	t = KT(42750, MY - 1000, 1600, "평균", 14, False, 0)
	' ---- h  predicted density
	Letter(43300, 8600, "k")
	KDensity(45700, 9800, 4100, 6600)
	' ---- group labels at the bottom
	KLine(600, 25300, 21200, 25300, 15, False)
	KLine(23700, 25300, 33000, 25300, 15, False)
	KLine(34500, 25300, 49600, 25300, 15, False)
	t = KT(600, 25600, 20600, "Δ의 정의와 소행성 관측 자료", 18, True, 3)
	t = KT(23700, 25600, 9300, "특징 추출", 18, True, 3)
	t = KT(34500, 25600, 15100, "앙상블 Δ 예측", 18, True, 3)
	' shift down to make room for the learning-target line along the top
	For q = n0 To oPage.Count - 1
		sh = oPage.getByIndex(q)
		ps = sh.Position
		ps.Y = ps.Y + 1300
		sh.Position = ps
	Next
	s = Poly(Array(18100, 18100, 47750, 47750), Array(4300 + 1300 - 2500 - 150, 500, 500, 9800 + 1300 - 150), False)
	LineCol(s, K_RED, 30) : Dashed(s)
	s.LineEndName = "Arrow" : s.LineEndWidth = 300
	t = TB(30000, 600, 8000, "학습 정답 (예측 대상)", 14, False, K_RED, 3, 0)
	' move everything drawn here to (dx, dy) and group it
	Dim coll As Object
	coll = createUnoService("com.sun.star.drawing.ShapeCollection")
	For q = n0 To oPage.Count - 1
		sh = oPage.getByIndex(q)
		ps = sh.Position
		ps.X = ps.X + dx : ps.Y = ps.Y + dy
		sh.Position = ps
		coll.add(sh)
	Next
	oPage.group(coll)
End Sub

Sub BuildPipelineNC()
	Dim a(0) As New com.sun.star.beans.PropertyValue
	a(0).Name = "Hidden" : a(0).Value = True
	oDoc = StarDesktop.loadComponentFromURL("private:factory/simpress", "_blank", 0, a())
	oPage = oDoc.DrawPages.getByIndex(0)
	Dim i As Integer
	For i = oPage.Count - 1 To 0 Step -1
		oPage.remove(oPage.getByIndex(i))
	Next
	oPage.Width = 50000 : oPage.Height = 27200
	oPage.BorderLeft = 0 : oPage.BorderRight = 0 : oPage.BorderTop = 0 : oPage.BorderBottom = 0
	oPage.Height = 28500
	DrawPipeline(0, 0)
	' export
	Dim p(0) As New com.sun.star.beans.PropertyValue
	p(0).Name = "FilterName"
	p(0).Value = "impress8" : oDoc.storeToURL(gRoot & "figures/poster_lo/fig_pipeline.odp", p())
	p(0).Value = "impress_pdf_Export" : oDoc.storeToURL(gRoot & "figures/poster_lo/fig_pipeline.pdf", p())
	Dim f As Object
	f = createUnoService("com.sun.star.drawing.GraphicExportFilter")
	f.setSourceDocument(oPage)
	Dim fd(1) As New com.sun.star.beans.PropertyValue
	fd(0).Name = "PixelWidth" : fd(0).Value = 5000
	fd(1).Name = "PixelHeight" : fd(1).Value = 3200
	Dim e(2) As New com.sun.star.beans.PropertyValue
	e(0).Name = "URL" : e(0).Value = gRoot & "figures/poster_lo/fig_pipeline.png"
	e(1).Name = "MediaType" : e(1).Value = "image/png"
	e(2).Name = "FilterData" : e(2).Value = fd()
	f.filter(e())
	Dim es(1) As New com.sun.star.beans.PropertyValue
	es(0).Name = "URL" : es(0).Value = gRoot & "figures/poster_lo/fig_pipeline.svg"
	es(1).Name = "MediaType" : es(1).Value = "image/svg+xml"
	f.filter(es())
	oDoc.close(True)
End Sub

' ================================================================ mesh renderer (flat Lambert shading, painter's order)

Sub LoadTri(rel As String)
	Dim txt As String, tok, i As Long, k As Long, n As Long
	txt = ReadText(rel)
	txt = Replace(txt, Chr(10), " ")
	txt = Replace(txt, Chr(9), " ")
	Do While InStr(txt, "  ") > 0
		txt = Replace(txt, "  ", " ")
	Loop
	tok = Split(Trim(txt), " ")
	MNV = CLng(tok(0)) : MNF = CLng(tok(1))
	ReDim MVX(MNV - 1) : ReDim MVY(MNV - 1) : ReDim MVZ(MNV - 1)
	ReDim MF(MNF - 1, 3)
	k = 2
	For i = 0 To MNV - 1
		MVX(i) = Val(tok(k)) : MVY(i) = Val(tok(k + 1)) : MVZ(i) = Val(tok(k + 2)) : k = k + 3
	Next
	For i = 0 To MNF - 1
		MF(i, 0) = CLng(tok(k)) - 1 : MF(i, 1) = CLng(tok(k + 1)) - 1 : MF(i, 2) = CLng(tok(k + 2)) - 1 : MF(i, 3) = -1
		k = k + 3
	Next
End Sub

' triaxial ellipsoid (semi-axes ax, by, cz) with an optional low-order bump field
Sub GenEllipsoid(ax As Double, bw As Double, cz As Double, bumps As Boolean)
	Dim nl As Integer, nm As Integer, i As Integer, j As Integer, th As Double, ph As Double, r As Double, k As Long
	nl = 34 : nm = 68
	MNV = (nl + 1) * nm : MNF = nl * nm
	ReDim MVX(MNV - 1) : ReDim MVY(MNV - 1) : ReDim MVZ(MNV - 1)
	ReDim MF(MNF - 1, 3)
	For i = 0 To nl
		th = 3.14159265 * i / nl
		For j = 0 To nm - 1
			ph = 2 * 3.14159265 * j / nm
			r = 1
			If bumps Then r = 1 + 0.07 * Sin(th) ^ 2 * Cos(3 * ph + 0.5) + 0.05 * Sin(th) ^ 2 * Sin(2 * ph + 1.2) + 0.04 * Sin(th) ^ 3 * Cos(4 * ph + 0.3)
			k = i * nm + j
			MVX(k) = ax * r * Sin(th) * Cos(ph)
			MVY(k) = bw * r * Sin(th) * Sin(ph)
			MVZ(k) = cz * r * Cos(th)
		Next
	Next
	k = 0
	For i = 0 To nl - 1
		For j = 0 To nm - 1
			MF(k, 0) = i * nm + j
			MF(k, 1) = (i + 1) * nm + j
			MF(k, 2) = (i + 1) * nm + (j + 1) Mod nm
			MF(k, 3) = i * nm + (j + 1) Mod nm
			k = k + 1
		Next
	Next
End Sub

' render the current mesh centred at (cx, cy); radius R maps to rmax of the mesh.
' rotation phi about z, then tilt t about the screen x axis; viewer looks along +y.
Function RenderMesh(cx As Long, cy As Long, R As Long, phi As Double, t As Double) As Double
	Dim i As Long, j As Integer, nvtx As Integer, rmax As Double, x As Double, y As Double, z As Double
	Dim PX(MNV - 1) As Double, PY(MNV - 1) As Double, PZ(MNV - 1) As Double
	If phi < 0 Then
		Dim bp As Double, bw0 As Double, pp As Double, xmn As Double, xmx As Double, q As Long
		bw0 = 0
		For pp = 0 To 3.1 Step 0.1
			xmn = 1E9 : xmx = -1E9
			For q = 0 To MNV - 1
				x = MVX(q) * Cos(pp) - MVY(q) * Sin(pp)
				If x < xmn Then xmn = x
				If x > xmx Then xmx = x
			Next
			If xmx - xmn > bw0 Then bw0 = xmx - xmn : bp = pp
		Next
		phi = bp + 0.35
	End If
	rmax = 0
	For i = 0 To MNV - 1
		x = MVX(i) * Cos(phi) - MVY(i) * Sin(phi)
		y = MVX(i) * Sin(phi) + MVY(i) * Cos(phi)
		z = MVZ(i)
		PX(i) = x
		PY(i) = y * Cos(t) - z * Sin(t)
		PZ(i) = y * Sin(t) + z * Cos(t)
		If Sqr(x * x + y * y + z * z) > rmax Then rmax = Sqr(x * x + y * y + z * z)
	Next
	' visible faces, depth and shade
	Dim vis(MNF - 1) As Long, dep(MNF - 1) As Double, shd(MNF - 1) As Double, nvis As Long
	Dim ux As Double, uy As Double, uz As Double, vx As Double, vy As Double, vz As Double
	Dim nx As Double, ny As Double, nz As Double, nn As Double, lx As Double, ly As Double, lz As Double, d As Double
	lx = -0.45 : ly = -0.75 : lz = 0.48
	nn = Sqr(lx * lx + ly * ly + lz * lz) : lx = lx / nn : ly = ly / nn : lz = lz / nn
	nvis = 0
	For i = 0 To MNF - 1
		ux = PX(MF(i, 1)) - PX(MF(i, 0)) : uy = PY(MF(i, 1)) - PY(MF(i, 0)) : uz = PZ(MF(i, 1)) - PZ(MF(i, 0))
		vx = PX(MF(i, 2)) - PX(MF(i, 0)) : vy = PY(MF(i, 2)) - PY(MF(i, 0)) : vz = PZ(MF(i, 2)) - PZ(MF(i, 0))
		nx = uy * vz - uz * vy : ny = uz * vx - ux * vz : nz = ux * vy - uy * vx
		nn = Sqr(nx * nx + ny * ny + nz * nz)
		If nn > 0 Then
			nx = nx / nn : ny = ny / nn : nz = nz / nn
			' outward normal: make it point away from the centroid of the body (origin)
			d = (PX(MF(i, 0)) * nx + PY(MF(i, 0)) * ny + PZ(MF(i, 0)) * nz)
			If d < 0 Then nx = -nx : ny = -ny : nz = -nz
			If ny < 0.02 Or True Then
				If ny < 0 Then
					vis(nvis) = i
					dep(nvis) = (PY(MF(i, 0)) + PY(MF(i, 1)) + PY(MF(i, 2))) / 3
					d = nx * lx + ny * ly + nz * lz
					If d < 0 Then d = 0
					shd(nvis) = d
					nvis = nvis + 1
				End If
			End If
		End If
	Next
	' sort by depth, far (large y) first: shell sort
	Dim gap As Long, a As Long, b As Long, tv As Long, td As Double, ts As Double
	gap = nvis \ 2
	Do While gap > 0
		For a = gap To nvis - 1
			tv = vis(a) : td = dep(a) : ts = shd(a)
			b = a
			Do While b >= gap
				If dep(b - gap) >= td Then Exit Do
				vis(b) = vis(b - gap) : dep(b) = dep(b - gap) : shd(b) = shd(b - gap)
				b = b - gap
			Loop
			vis(b) = tv : dep(b) = td : shd(b) = ts
		Next
		gap = gap \ 2
	Loop
	Dim s As Object, g As Integer, f As Long, sc As Double, gc As Long
	sc = R / rmax
	gTopY = 1E9
	For i = 0 To MNV - 1
		If cy - sc * PZ(i) < gTopY Then gTopY = cy - sc * PZ(i)
	Next
	For a = 0 To nvis - 1
		f = vis(a)
		If MF(f, 3) < 0 Then
			s = Poly(Array(CLng(cx + sc * PX(MF(f, 0))), CLng(cx + sc * PX(MF(f, 1))), CLng(cx + sc * PX(MF(f, 2)))), _
				Array(CLng(cy - sc * PZ(MF(f, 0))), CLng(cy - sc * PZ(MF(f, 1))), CLng(cy - sc * PZ(MF(f, 2)))), True)
		Else
			s = Poly(Array(CLng(cx + sc * PX(MF(f, 0))), CLng(cx + sc * PX(MF(f, 1))), CLng(cx + sc * PX(MF(f, 2))), CLng(cx + sc * PX(MF(f, 3)))), _
				Array(CLng(cy - sc * PZ(MF(f, 0))), CLng(cy - sc * PZ(MF(f, 1))), CLng(cy - sc * PZ(MF(f, 2))), CLng(cy - sc * PZ(MF(f, 3)))), True)
		End If
		g = 62 + 180 * shd(a)
		gc = CLng(g) * 65793
		s.FillColor = gc
		s.LineStyle = com.sun.star.drawing.LineStyle.SOLID
		s.LineColor = gc : s.LineWidth = 0
	Next
	RenderMesh = sc
End Function

Sub BodyAxis(cx As Long, ytop As Long, lab As String)
	Dim t As Object
	KLine(cx, ytop, cx, ytop - 1300, 25, True)
	t = KT(cx + 150, ytop - 1500, 2500, lab, 15, False, 0)
End Sub

Sub FigExport(fname As String, pw As Long, ph As Long)
	Dim p(0) As New com.sun.star.beans.PropertyValue
	p(0).Name = "FilterName"
	p(0).Value = "impress8" : oDoc.storeToURL(gRoot & "figures/poster_lo/" & fname & ".odp", p())
	p(0).Value = "impress_pdf_Export" : oDoc.storeToURL(gRoot & "figures/poster_lo/" & fname & ".pdf", p())
	Dim f As Object
	f = createUnoService("com.sun.star.drawing.GraphicExportFilter")
	f.setSourceDocument(oPage)
	Dim es(1) As New com.sun.star.beans.PropertyValue
	es(0).Name = "URL" : es(0).Value = gRoot & "figures/poster_lo/" & fname & ".svg"
	es(1).Name = "MediaType" : es(1).Value = "image/svg+xml"
	f.filter(es())
	oDoc.close(True)
End Sub

Sub NewFig(w As Long, h As Long)
	Dim a(0) As New com.sun.star.beans.PropertyValue
	a(0).Name = "Hidden" : a(0).Value = True
	oDoc = StarDesktop.loadComponentFromURL("private:factory/simpress", "_blank", 0, a())
	oPage = oDoc.DrawPages.getByIndex(0)
	Dim i As Integer
	For i = oPage.Count - 1 To 0 Step -1
		oPage.remove(oPage.getByIndex(i))
	Next
	oPage.Width = w : oPage.Height = h
	oPage.BorderLeft = 0 : oPage.BorderRight = 0 : oPage.BorderTop = 0 : oPage.BorderBottom = 0
End Sub

' ================================================================ figure 1: what Δ is
Sub BuildFig1()
	NewFig(31000, 13000)
	Dim t As Object, s As Object, sc As Double
	' a  ellipsoid solution (9327: a/b 1.95, b/c 1.26)
	Letter(200, 200, "a")
	GenEllipsoid(1.95 * 1.26, 1.26, 1, False)
	sc = RenderMesh(5000, 6300, 4000, -1, 0.17)
	BodyAxis(5000, gTopY - 100, "자전축")
	t = KT(1000, 10600, 8000, "타원체 해", 16, False, 3)
	' b  convex solution (DH2026 model of 9327)
	Letter(10300, 200, "b")
	LoadTri("figures/poster_data/model_9327_1.tri")
	sc = RenderMesh(15300, 6300, 4300, -1, 0.17)
	BodyAxis(15300, gTopY - 100, "자전축")
	t = KT(11000, 10600, 8000, "볼록 해 (DH2026)", 16, False, 3)
	' c  pole directions on the sky and the angle between them
	Letter(20600, 200, "c")
	Dim cx As Long, cy As Long, r As Long, i As Integer
	cx = 25800 : cy = 6300 : r = 3700
	s = Ell(cx, cy, 2 * r, 2 * r)
	s.FillColor = &HFFFFFF : LineCol(s, K_INK, 22)
	s = Ell(cx, cy, 2 * r, 2 * r * 0.32)
	NoFill(s) : LineCol(s, &HC8C8C8, 15) : Dashed(s)
	s = Ell(cx, cy, 2 * r * 0.45, 2 * r)
	NoFill(s) : LineCol(s, &HC8C8C8, 15)
	Dim a1 As Double, a2 As Double
	a1 = 1.28 : a2 = 1.72
	s = Poly(Array(cx, cx + r * 0.9 * Cos(a1)), Array(cy, cy - r * 0.9 * Sin(a1)), False)
	LineCol(s, &H8C8C8C, 45) : s.LineEndName = "Arrow" : s.LineEndWidth = 380
	s = Poly(Array(cx, cx + r * 0.9 * Cos(a2)), Array(cy, cy - r * 0.9 * Sin(a2)), False)
	LineCol(s, K_INK, 45) : s.LineEndName = "Arrow" : s.LineEndWidth = 380
	s = Ell(cx, cy, r * 1.1, r * 1.1)
	s.CircleKind = com.sun.star.drawing.CircleKind.ARC
	s.CircleStartAngle = CLng(a1 * 18000 / 3.14159265)
	s.CircleEndAngle = CLng(a2 * 18000 / 3.14159265)
	NoFill(s) : LineCol(s, K_RED, 35)
	t = TB(cx - 600, cy - r * 0.55 - 1050, 1200, "Δ", 18, False, K_RED, 3, 0)
	t = KT(cx + r * 0.9 * Cos(a1) + 1100, cy - r * 0.9 * Sin(a1) + 100, 3000, "타원체 극", 13, False, 0)
	t.CharColor = &H6E6E6E
	t = KT(cx + r * 0.9 * Cos(a2) - 4000, cy - r * 0.9 * Sin(a2) + 100, 3000, "볼록 극", 13, False, 2)
	t = KT(21300, 10600, 9000, "극 방향 차이", 16, False, 3)
	FigExport("fig1_delta", 3100, 1300)
End Sub

' ================================================================ poster v3 (IMRaD, figure 2 in the middle)
Sub PrepTemplate()
	Dim a(0) As New com.sun.star.beans.PropertyValue
	a(0).Name = "Hidden" : a(0).Value = True
	oDoc = StarDesktop.loadComponentFromURL(gRoot & "figures/poster_src/template.pptx", "_blank", 0, a())
	oPage = oDoc.DrawPages.getByIndex(0)
	Dim i As Integer, s As Object, nm As String
	For i = oPage.Count - 1 To 0 Step -1
		s = oPage.getByIndex(i)
		nm = s.Name
		If nm <> "Google Shape;84;p1" And nm <> "Google Shape;85;p1" And nm <> "Google Shape;86;p1" And nm <> "Google Shape;101;p1" Then
			oPage.remove(s)
		End If
	Next
	For i = 0 To oPage.Count - 1
		s = oPage.getByIndex(i)
		If s.Name = "Google Shape;86;p1" Then
			s.String = "타원체 해의 오차 예측을 통한 소행성 광도곡선 역산의 효율화"
			Dim tc As Object
			tc = s.Text.createTextCursor()
			tc.gotoStart(False) : tc.gotoEnd(True)
			tc.CharHeight = 44 : tc.CharHeightAsian = 44
			tc.CharFontName = FONT : tc.CharFontNameAsian = FONT
			tc.CharWeight = com.sun.star.awt.FontWeight.BOLD
			tc.CharColor = &HFFFFFF
			tc.ParaAdjust = com.sun.star.style.ParagraphAdjust.CENTER
			s.TextAutoGrowHeight = False
			s.TextVerticalAdjust = com.sun.star.drawing.TextVerticalAdjust.CENTER
			s.Position = Pt(6500, 250)
			s.Size = Sz(46400, 3300)
		End If
	Next
	Dim t As Object
	t = TB(6500, 4000, 46400, ReadText("poster_text/team.txt"), 24, False, &HFFFFFF, 3, 0)
End Sub

' LibreOffice keeps a theme-colour reference (accent1) next to FillColor; PPTX export writes the theme
' reference, so Google Slides paints every filled shape blue. Drop the reference and keep the RGB.
Sub PlainFill(sh As Object)
	Dim i As Long, c As Long
	On Error Resume Next
	If sh.supportsService("com.sun.star.drawing.GroupShape") Then
		For i = 0 To sh.Count - 1
			PlainFill(sh.getByIndex(i))
		Next
		Exit Sub
	End If
	c = sh.FillColor
	sh.setPropertyToDefault("FillComplexColor")
	sh.setPropertyToDefault("FillColorTheme")
	sh.FillColor = c
	c = sh.LineColor
	sh.setPropertyToDefault("LineComplexColor")
	sh.LineColor = c
End Sub

Sub PlainFillAll()
	Dim p As Integer, i As Long, pg As Object, st As Object, nm, k As Integer
	On Error Resume Next
	st = oDoc.StyleFamilies.getByName("graphics")
	nm = st.getElementNames()
	Log("graphics styles " & Join(nm, ","))
	Dim sh0 As Object
	sh0 = oDoc.DrawPages.getByIndex(0).getByIndex(0)
	Log("has FillComplexColor " & sh0.getPropertySetInfo().hasPropertyByName("FillComplexColor") & " FillColorTheme " & sh0.getPropertySetInfo().hasPropertyByName("FillColorTheme"))
	For k = 0 To UBound(nm)
		Dim gs As Object
		gs = st.getByName(nm(k))
		gs.setPropertyToDefault("FillComplexColor")
		gs.setPropertyToDefault("LineComplexColor")
		If Err Then Log("style err " & Err & " " & Error$) : Err = 0
	Next
	For p = 0 To oDoc.DrawPages.Count - 1
		pg = oDoc.DrawPages.getByIndex(p)
		For i = 0 To pg.Count - 1
			PlainFill(pg.getByIndex(i))
		Next
	Next
End Sub

Sub SaveAll(name As String)
	Dim p(0) As New com.sun.star.beans.PropertyValue
	p(0).Name = "FilterName"
	p(0).Value = "impress8" : oDoc.storeToURL(gRoot & "poster/" & name & ".odp", p())
	p(0).Value = "Impress MS PowerPoint 2007 XML" : oDoc.storeToURL(gRoot & "poster/" & name & ".pptx", p())
	p(0).Value = "impress_pdf_Export" : oDoc.storeToURL(gRoot & "poster/" & name & ".pdf", p())
	Dim f As Object
	f = createUnoService("com.sun.star.drawing.GraphicExportFilter")
	f.setSourceDocument(oPage)
	Dim fd(1) As New com.sun.star.beans.PropertyValue
	fd(0).Name = "PixelWidth" : fd(0).Value = 1600
	fd(1).Name = "PixelHeight" : fd(1).Value = 2265
	Dim e(2) As New com.sun.star.beans.PropertyValue
	e(0).Name = "URL" : e(0).Value = gRoot & "poster/" & name & "_preview.png"
	e(1).Name = "MediaType" : e(1).Value = "image/png"
	e(2).Name = "FilterData" : e(2).Value = fd()
	f.filter(e())
	oDoc.close(True)
End Sub

Function ImgWH(rel As String, x As Long, y As Long, w As Long, h As Long) As Long
	Dim gpv As Object, g As Object, s As Object
	gpv = createUnoService("com.sun.star.graphic.GraphicProvider")
	Dim p(0) As New com.sun.star.beans.PropertyValue
	p(0).Name = "URL" : p(0).Value = gRoot & rel
	g = gpv.queryGraphic(p())
	s = oDoc.createInstance("com.sun.star.drawing.GraphicObjectShape")
	oPage.add(s)
	s.Graphic = g
	s.Position = Pt(x, y)
	s.Size = Sz(w, h)
	ImgWH = y + h
End Function

Function PHead(x As Long, y As Long, w As Long, t As String) As Long
	Dim s As Object, l As Object
	s = TB(x, y, w, t, 32, True, NAVY, 0, 0)
	l = Poly(Array(x, x + w), Array(y + s.Size.Height + 200, y + s.Size.Height + 200), False)
	LineCol(l, NAVY, 45)
	PHead = y + s.Size.Height + 700
End Function

Function Para(x As Long, y As Long, w As Long, rel As String, size As Double) As Long
	Dim s As Object
	s = TB(x, y, w, ReadText(rel), size, False, TXT, 0, 300)
	' left aligned
	Para = y + s.Size.Height
End Function

Function Cap(x As Long, y As Long, w As Long, idx As Integer, size As Double, dir As String) As Long
	Dim s As Object, lines
	lines = Split(ReadText(dir & "captions.txt"), Chr(10))
	s = TB(x, y, w, lines(idx), size, False, GRAY, 0, 0)
	Cap = y + s.Size.Height
End Function

Function Mx(a As Long, b As Long) As Long
	Mx = IIf(a > b, a, b)
End Function

' editable LibreOffice chart (OLE object) of the savings curve at tau = 30 deg, Nature Communications style
Function SavingsChart(x As Long, y As Long, w As Long, h As Long) As Long
	Dim sh As Object, ch As Object, oD As Object, lines, f, i As Integer, j As Integer, n As Integer
	sh = oDoc.createInstance("com.sun.star.drawing.OLE2Shape")
	oPage.add(sh)
	sh.CLSID = "12dcae26-281f-416f-a234-c3086127382e"
	sh.Position = Pt(x, y)
	sh.Size = Sz(w, h)
	ch = sh.Model
	ch.lockControllers()
	oD = ch.createInstance("com.sun.star.chart.XYDiagram")
	ch.setDiagram(oD)
	oD = ch.Diagram
	oD.SymbolType = com.sun.star.chart.ChartSymbolType.NONE
	oD.Lines = True
	lines = Split(ReadText("figures/poster_data/savings_tau30.csv"), Chr(10))
	n = UBound(lines)
	Dim hdr
	hdr = Split(lines(0), ",")
	Dim dat(n - 1), r() As Double
	For i = 1 To n
		f = Split(lines(i), ",")
		ReDim r(UBound(hdr)) As Double
		For j = 0 To UBound(hdr)
			r(j) = Val(f(j))
		Next
		dat(i - 1) = r
	Next
	Dim cd(UBound(hdr)) As String, rd(n - 1) As String
	For j = 0 To UBound(hdr)
		cd(j) = hdr(j)
	Next
	For i = 0 To n - 1
		rd(i) = ""
	Next
	ch.Data.setData(dat)
	ch.Data.setColumnDescriptions(cd)
	ch.Data.setRowDescriptions(rd)
	ch.Area.LineStyle = com.sun.star.drawing.LineStyle.NONE
	ch.HasMainTitle = False
	ch.HasLegend = True
	ch.Legend.Alignment = com.sun.star.chart.ChartLegendPosition.BOTTOM
	ch.Legend.LineStyle = com.sun.star.drawing.LineStyle.NONE
	ch.Legend.FillStyle = com.sun.star.drawing.FillStyle.NONE
	ChFont(ch.Legend, 13)
	oD.HasXAxisTitle = True : oD.XAxisTitle.String = "볼록 탐색 생략 비율 (%)" : ChFont(oD.XAxisTitle, 16)
	oD.HasYAxisTitle = True : oD.YAxisTitle.String = "생략 천체 중 틀린 판정 (%)" : ChFont(oD.YAxisTitle, 16)
	ChFont(oD.XAxis, 14) : ChFont(oD.YAxis, 14)
	oD.HasXAxisGrid = False : oD.HasYAxisGrid = False
	oD.Wall.FillStyle = com.sun.star.drawing.FillStyle.NONE
	oD.Wall.LineStyle = com.sun.star.drawing.LineStyle.SOLID
	oD.Wall.LineColor = K_INK : oD.Wall.LineWidth = 20
	oD.XAxis.AutoMin = False : oD.XAxis.Min = 0 : oD.XAxis.AutoMax = False : oD.XAxis.Max = 100 : oD.XAxis.StepMain = 20
	oD.YAxis.AutoMin = False : oD.YAxis.Min = 0 : oD.YAxis.AutoMax = False : oD.YAxis.Max = 16 : oD.YAxis.StepMain = 4
	Dim cols, kinds, ws, sr As Object
	cols = Array(&HD62728, K_INK, &H8C8C8C, &HBDBDBD)
	kinds = Array(0, 0, 1, 2)
	ws = Array(60, 35, 35, 35)
	For i = 0 To 3
		sr = ch.getFirstDiagram().getCoordinateSystems()(0).getChartTypes()(0).getDataSeries()(i)
		sr.Color = cols(i) : sr.LineWidth = ws(i)
		If kinds(i) = 0 Then sr.LineStyle = com.sun.star.drawing.LineStyle.SOLID
		If kinds(i) > 0 Then
			Dim d As Object
			d = CreateUnoStruct("com.sun.star.drawing.LineDash")
			d.Style = com.sun.star.drawing.DashStyle.RECT
			If kinds(i) = 2 Then
				d.Dots = 1 : d.DotLen = 60 : d.Dashes = 0 : d.DashLen = 0 : d.Distance = 160
			Else
				d.Dots = 0 : d.DotLen = 0 : d.Dashes = 1 : d.DashLen = 350 : d.Distance = 200
			End If
			sr.LineStyle = com.sun.star.drawing.LineStyle.DASH
			sr.LineDash = d
		End If
	Next
	ch.unlockControllers()
	SavingsChart = y + h
End Function

Sub ChFont(o As Object, size As Double)
	On Error Resume Next
	o.CharFontName = FONT : o.CharFontNameAsian = FONT : o.CharHeight = size : o.CharHeightAsian = size
	o.CharColor = K_INK
End Sub

' savings curve at tau = 30 deg drawn as plain shapes (editable), same style as figure 1
Function SavingsShapes(x As Long, y As Long, w As Long, h As Long) As Long
	Dim px As Long, py As Long, pw As Long, ph As Long, k As Integer, s As Object, t As Object
	px = x + 3800 : py = y + 300 : pw = w - 4100 : ph = h - 5200
	KAxes(px, py, pw, ph, 0, 100, 0, 16, Array(0, 20, 40, 60, 80, 100), Array("0", "20", "40", "60", "80", "100"), Array(0, 4, 8, 12, 16), Array("0", "4", "8", "12", "16"), "볼록 탐색 생략 비율 (%)", "")
	t = KT(px - 3000, py + ph / 2 - 1000, 5200, "틀린 판정 (%)", 16, False, 3)
	t.RotateAngle = 9000
	t.Position = Pt(px - 3900, py + ph / 2 + t.Size.Width / 2)
	Dim cols, ws, dsh, names
	cols = Array(&HD62728, K_INK, &H8C8C8C, &HBDBDBD)
	ws = Array(60, 30, 30, 30)
	dsh = Array(False, False, True, True)
	names = Array("Δ 모델 (전체 특징)", "Δ 모델 (기본 특징)", "단일 특징 규칙", "무작위 선택")
	For k = 3 To 0 Step -1
		CsvLine("figures/poster_data/savings_tau30.csv", k + 1, px, py, pw, ph, 0, 100, 0, 16, cols(k))
		s = oPage.getByIndex(oPage.Count - 1)
		s.LineWidth = ws(k)
		If dsh(k) Then Dashed(s)
	Next
	' legend below the axes, two by two
	Dim lx As Long, ly As Long
	For k = 0 To 3
		lx = px + (k Mod 2) * (pw / 2)
		ly = py + ph + 2200 + (k \ 2) * 750
		s = Poly(Array(lx, lx + 1200), Array(ly + 330, ly + 330), False)
		LineCol(s, cols(k), ws(k))
		If dsh(k) Then Dashed(s)
		t = KT(lx + 1400, ly, pw / 2 - 1500, names(k), 13, False, 0)
	Next
	SavingsShapes = y + h
End Function

Sub BuildV3(dir As String, outname As String, BS As Double)
	Const G = 900
	Dim y As Long, yl As Long, yr As Long, t As Object
	Dim L As Long, RXX As Long, W As Long, C As Long
	L = 2300 : W = 54800 : C = 26300 : RXX = L + W - C
	y = 7200
	' ---- abstract | introduction
	yl = PHead(L, y, C, "초록")
	yl = Para(L, yl, C, dir & "abstract.txt", BS)
	yr = PHead(RXX, y, C, "서론")
	yr = Para(RXX, yr, C, dir & "intro.txt", BS)
	y = Mx(yl, yr) + G
	Log("intro end " & y)
	' ---- methods
	y = PHead(L, y, W, "방법")
	DrawPipeline(L + (W - 50000) / 2, y)
	y = y + 28500
	y = Cap(L, y + 150, W, 0, BS - 2, dir) + 700
	Log("fig2 end " & y)
	Dim cw As Long, k As Integer, yy As Long, ym As Long, heads
	heads = Array("Δ의 정의와 소행성 관측 자료", "특징 추출", "앙상블 Δ 예측")
	Dim fr, xk As Long, wk As Long
	fr = Array(0.42, 0.29, 0.29)
	ym = y : xk = L
	For k = 0 To 2
		wk = (W - 2 * 1500) * fr(k)
		t = TB(xk, y, wk, heads(k), BS + 1, True, NAVY, 0, 0)
		yy = Para(xk, y + t.Size.Height + 200, wk, dir & "method" & (k + 1) & ".txt", BS)
		ym = Mx(ym, yy)
		xk = xk + wk + 1500
	Next
	y = ym + G
	Log("methods end " & y)
	' ---- results (chart + text) | discussion
	Dim wc As Long, wt As Long, xd As Long, wd As Long
	wc = 15500 : wt = 18000 : xd = L + wc + 1200 + wt + 1600 : wd = L + W - xd
	yl = PHead(L, y, wc + 1200 + wt, "결과 및 분석")
	yy = SavingsShapes(L, yl, wc, CLng(wc * 0.72))
	yy = Cap(L, yy + 150, wc, 1, BS - 2, dir)
	yl = Mx(yy, Para(L + wc + 1200, yl, wt, dir & "results.txt", BS))
	yr = PHead(xd, y, wd, "논의 및 결론")
	yr = Para(xd, yr, wd, dir & "discussion.txt", BS) + 400
	t = TB(xd, yr, wd, ReadText(dir & "refs.txt"), 10, False, GRAY, 0, 40)
	yr = yr + t.Size.Height
	Log("left end " & yl & " right end " & yr)
End Sub
