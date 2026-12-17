Const FONT = "Noto Sans CJK KR"
Const C_FINAL = &H1F4E9C
Const C_BASE = &H7FA7D9
Const C_RULE = &H8C8C8C
Const C_RAND = &HC8C8C8
Const C_ACCENT = &HC0392B

Dim gIn As String
Dim gOut As String

Dim gStep As String
Dim gScale As Double
Dim gSuf As String

Sub Log(msg As String)
	Dim n As Integer
	n = FreeFile
	Open Environ("HOME") & "/basic.log" For Append As #n
	Print #n, msg
	Close #n
End Sub

Sub MainAll
	On Error GoTo Fail
	gIn = "file:///path/to/asteroid-ellipsoid-delta/figures/poster_data/"
	gOut = "file:///path/to/asteroid-ellipsoid-delta/figures/poster_lo/"
	Dim pass As Integer
	For pass = 0 To 1
	If pass = 0 Then
		gScale = 1 : gSuf = ""
	Else
		gScale = 0.75 : gSuf = "_s"
	End If
	gStep = "savings15" : Log(gStep) : Savings("savings_tau15", "극 허용 오차 15°", 40)
	gStep = "savings30" : Log(gStep) : Savings("savings_tau30", "극 허용 오차 30°", 16)
	gStep = "auc" : Log(gStep) : AucTau()
	gStep = "ablation" : Log(gStep) : Ablation()
	gStep = "learning" : Log(gStep) : Learning()
	gStep = "corr_beta" : Log(gStep) : Correction("correction_beta", "|β 볼록 − β 타원체| (°)")
	gStep = "corr_ab" : Log(gStep) : Correction("correction_ab", "|a/b 볼록 − a/b 타원체|")
	gStep = "calib" : Log(gStep) : Calibration()
	Next
	gScale = 1 : gSuf = ""
	gStep = "obs" : Log(gStep) : ObsX()
	gStep = "fold" : Log(gStep) : FoldX()
	gStep = "decision" : Log(gStep) : Decision()
	Log("done")
	StarDesktop.terminate()
	Exit Sub
Fail:
	Log("ERROR in " & gStep & " code " & Err & " line " & Erl & " " & Error$)
	StarDesktop.terminate()
End Sub

Function OpenCsv(name As String) As Object
	Dim a(2) As New com.sun.star.beans.PropertyValue
	a(0).Name = "FilterName" : a(0).Value = "Text - txt - csv (StarCalc)"
	a(1).Name = "FilterOptions" : a(1).Value = "44,34,76,1,,1033"
	a(2).Name = "Hidden" : a(2).Value = True
	OpenCsv = StarDesktop.loadComponentFromURL(gIn & name & ".csv", "_blank", 0, a())
End Function

Function AddChart(oDoc As Object, rowHeaders As Boolean, w As Long, h As Long) As Object
	Dim oSheet As Object, oCur As Object
	oSheet = oDoc.Sheets.getByIndex(0)
	oCur = oSheet.createCursor()
	oCur.gotoEndOfUsedArea(False)
	Dim addr As New com.sun.star.table.CellRangeAddress
	addr.Sheet = 0 : addr.StartColumn = 0 : addr.StartRow = 0
	addr.EndColumn = oCur.RangeAddress.EndColumn : addr.EndRow = oCur.RangeAddress.EndRow
	Dim r As New com.sun.star.awt.Rectangle
	r.X = 20000 : r.Y = 1000 : r.Width = w : r.Height = h
	oSheet.Charts.addNewByName("fig", r, Array(addr), True, rowHeaders)
	AddChart = oSheet.Charts.getByName("fig").EmbeddedObject
End Function

Sub StyleText(o As Object, size As Double)
	On Error Resume Next
	o.CharFontName = FONT : o.CharFontNameAsian = FONT : o.CharHeight = size : o.CharHeightAsian = size
	o.CharColor = &H333333
	o.ParaIsCharacterDistance = False
End Sub

Sub StyleCommon(oChart As Object, title As String, xt As String, yt As String)
	Dim oD As Object
	oD = oChart.Diagram
	oChart.Area.LineStyle = com.sun.star.drawing.LineStyle.NONE
	oChart.HasMainTitle = (title <> "")
	If title <> "" Then
		oChart.Title.String = title
		StyleText(oChart.Title, 20)
	End If
	oChart.HasLegend = True
	oChart.Legend.Alignment = com.sun.star.chart.ChartLegendPosition.BOTTOM
	oChart.Legend.LineStyle = com.sun.star.drawing.LineStyle.NONE
	oChart.Legend.FillStyle = com.sun.star.drawing.FillStyle.NONE
	StyleText(oChart.Legend, 15)
	oD.HasXAxisTitle = True : oD.XAxisTitle.String = xt : StyleText(oD.XAxisTitle, 17)
	oD.HasYAxisTitle = True : oD.YAxisTitle.String = yt : StyleText(oD.YAxisTitle, 17)
	StyleText(oD.XAxis, 15) : StyleText(oD.YAxis, 15)
	oD.Wall.LineStyle = com.sun.star.drawing.LineStyle.NONE
	oD.Wall.FillStyle = com.sun.star.drawing.FillStyle.NONE
	oD.HasXAxisGrid = False
	oD.HasYAxisGrid = True
	oD.YMainGrid.LineColor = &HE6E6E6
End Sub

Sub Dash(oP As Object, dotted As Boolean)
	Dim d As New com.sun.star.drawing.LineDash
	d.Style = com.sun.star.drawing.DashStyle.RECT
	If dotted Then
		d.Dots = 1 : d.DotLen = 60 : d.Dashes = 0 : d.DashLen = 0 : d.Distance = 160
	Else
		d.Dots = 0 : d.DotLen = 0 : d.Dashes = 1 : d.DashLen = 350 : d.Distance = 200
	End If
	oP.LineStyle = com.sun.star.drawing.LineStyle.DASH
	oP.LineDash = d
End Sub

' style data series i through the chart2 API (the old row properties ignore line colours)
' kind: 0 solid, 1 dashed, 2 dotted, 3 no line (symbols only)
Sub S2(oChart As Object, i As Integer, c As Long, w As Long, kind As Integer)
	Dim oS As Object
	oS = oChart.getFirstDiagram().getCoordinateSystems()(0).getChartTypes()(0).getDataSeries()(i)
	oS.Color = c
	oS.FillColor = c
	oS.LineWidth = w
	If kind = 0 Then oS.LineStyle = com.sun.star.drawing.LineStyle.SOLID
	If kind = 1 Then Dash(oS, False)
	If kind = 2 Then Dash(oS, True)
	If kind = 3 Then oS.LineStyle = com.sun.star.drawing.LineStyle.NONE
End Sub

' standard symbol (0 square, 1 diamond, 2 down arrow, ...) on data series i, chart2 API
Sub Sym(oChart As Object, i As Integer, c As Long, size As Long, std As Integer)
	Dim oS As Object
	oS = oChart.getFirstDiagram().getCoordinateSystems()(0).getChartTypes()(0).getDataSeries()(i)
	Dim s As New com.sun.star.chart2.Symbol
	s.Style = com.sun.star.chart2.SymbolStyle.STANDARD
	s.StandardSymbol = std
	s.Size = CreateSize(size)
	s.FillColor = c
	s.BorderColor = c
	oS.Symbol = s
End Sub

Sub IntFormat(oDoc As Object, ax As Object)
	Dim loc As New com.sun.star.lang.Locale
	Dim k As Long
	k = oDoc.NumberFormats.queryKey("#,##0", loc, False)
	If k = -1 Then k = oDoc.NumberFormats.addNew("#,##0", loc)
	ax.LinkNumberFormatToSource = False
	ax.NumberFormat = k
End Sub

Sub Finish(oDoc As Object, name As String, w As Long, h As Long)
	Dim oShape As Object, oF As Object
	oShape = oDoc.Sheets.getByIndex(0).DrawPage.getByIndex(0)
	oF = createUnoService("com.sun.star.drawing.GraphicExportFilter")
	oF.setSourceDocument(oShape)
	Dim fd(1) As New com.sun.star.beans.PropertyValue
	fd(0).Name = "PixelWidth" : fd(0).Value = CLng(w / 2540 * 300)
	fd(1).Name = "PixelHeight" : fd(1).Value = CLng(h / 2540 * 300)
	Dim ea(2) As New com.sun.star.beans.PropertyValue
	ea(0).Name = "URL" : ea(0).Value = gOut & name & gSuf & ".png"
	ea(1).Name = "MediaType" : ea(1).Value = "image/png"
	ea(2).Name = "FilterData" : ea(2).Value = fd()
	oF.filter(ea())
	Dim es(1) As New com.sun.star.beans.PropertyValue
	es(0).Name = "URL" : es(0).Value = gOut & name & gSuf & ".svg"
	es(1).Name = "MediaType" : es(1).Value = "image/svg+xml"
	oF.filter(es())
	Dim sa(0) As New com.sun.star.beans.PropertyValue
	sa(0).Name = "FilterName" : sa(0).Value = "calc8"
	oDoc.storeToURL(gOut & name & gSuf & ".ods", sa())
	oDoc.close(True)
End Sub

Sub XYLines(oChart As Object, symbols As Boolean)
	Dim oD As Object
	oD = oChart.createInstance("com.sun.star.chart.XYDiagram")
	oChart.setDiagram(oD)
	oD = oChart.Diagram
	If symbols Then
		oD.SymbolType = com.sun.star.chart.ChartSymbolType.AUTO
	Else
		oD.SymbolType = com.sun.star.chart.ChartSymbolType.NONE
	End If
	oD.Lines = True
End Sub

Sub Savings(name As String, title As String, ymax As Double)
	Dim oDoc As Object, oChart As Object, oD As Object, oP As Object
	Dim W As Long, H As Long
	W = 24000 * gScale : H = 15000 * gScale
	oDoc = OpenCsv(name)
	oChart = AddChart(oDoc, False, W, H)
	oChart.lockControllers()
	XYLines(oChart, False)
	StyleCommon(oChart, title, "볼록 탐색 생략 비율 (%)", "생략 천체 중 틀린 판정 (%)")
	oD = oChart.Diagram
	oD.XAxis.AutoMin = False : oD.XAxis.Min = 0 : oD.XAxis.AutoMax = False : oD.XAxis.Max = 100 : oD.XAxis.StepMain = 20
	oD.YAxis.AutoMin = False : oD.YAxis.Min = 0 : oD.YAxis.AutoMax = False : oD.YAxis.Max = ymax
	Dim cols : cols = Array(C_FINAL, C_BASE, C_RULE, C_RAND)
	Dim i As Integer
	For i = 0 To 3
		oP = oD.getDataRowProperties(i)
		oP.LineColor = cols(i) : oP.LineWidth = 90
		oP.SymbolType = com.sun.star.chart.ChartSymbolType.NONE
	Next
	Dim kinds : kinds = Array(0, 0, 1, 2)
	For i = 0 To 3
		S2(oChart, i, cols(i), 90, kinds(i))
	Next
	oChart.unlockControllers()
	Finish(oDoc, name, W, H)
End Sub

Sub AucTau
	Dim oDoc As Object, oChart As Object, oD As Object, oP As Object
	Dim W As Long, H As Long
	W = 20000 * gScale : H = 15000 * gScale
	oDoc = OpenCsv("auc_vs_tau")
	oChart = AddChart(oDoc, False, W, H)
	oChart.lockControllers()
	XYLines(oChart, True)
	StyleCommon(oChart, "허용 오차별 판정 성능", "극 허용 오차 τ (°)", "AUC")
	oD = oChart.Diagram
	oD.XAxis.AutoMin = False : oD.XAxis.Min = 0 : oD.XAxis.AutoMax = False : oD.XAxis.Max = 60 : oD.XAxis.StepMain = 10
	oD.YAxis.AutoMin = False : oD.YAxis.Min = 0.5 : oD.YAxis.AutoMax = False : oD.YAxis.Max = 1 : oD.YAxis.StepMain = 0.1
	Dim cols : cols = Array(C_FINAL, C_BASE, C_RULE)
	Dim i As Integer
	For i = 0 To 2
		oP = oD.getDataRowProperties(i)
		oP.LineColor = cols(i) : oP.LineWidth = 80
		oP.SymbolType = com.sun.star.chart.ChartSymbolType.SYMBOL0
		oP.SymbolSize = CreateSize(250)
		oP.FillColor = cols(i)
	Next
	Dim kinds : kinds = Array(0, 0, 1)
	For i = 0 To 2
		S2(oChart, i, cols(i), 80, kinds(i))
	Next
	oChart.unlockControllers()
	Finish(oDoc, "auc_vs_tau", W, H)
End Sub

Function CreateSize(s As Long) As Object
	Dim z As New com.sun.star.awt.Size
	z.Width = s : z.Height = s
	CreateSize = z
End Function

Sub Ablation
	Dim oDoc As Object, oChart As Object, oD As Object, oP As Object
	Dim W As Long, H As Long
	W = 22000 * gScale : H = 16000 * gScale
	If gScale < 1 Then H = 16000 * 1.0
	oDoc = OpenCsv("ablation")
	oChart = AddChart(oDoc, True, W, H)
	oChart.lockControllers()
	oD = oChart.createInstance("com.sun.star.chart.BarDiagram")
	oChart.setDiagram(oD)
	oD = oChart.Diagram
	oD.Vertical = True
	StyleCommon(oChart, "추가 특징 그룹별 효과", "", "AUC")
	oD.HasXAxisTitle = False
	oD.YAxis.AutoMin = False : oD.YAxis.Min = 0.76 : oD.YAxis.AutoMax = False : oD.YAxis.Max = 0.92 : oD.YAxis.StepMain = 0.04
	Dim cols : cols = Array(C_BASE, C_FINAL)
	Dim i As Integer
	For i = 0 To 1
		oP = oD.getDataRowProperties(i)
		oP.FillColor = cols(i)
		oP.DataCaption = com.sun.star.chart.ChartDataCaption.VALUE
		StyleText(oP, 13)
	Next
	S2(oChart, 0, cols(0), 0, 3)
	S2(oChart, 1, cols(1), 0, 3)
	Dim ds As Object, dp As Object
	ds = oChart.getFirstDiagram().getCoordinateSystems()(0).getChartTypes()(0).getDataSeries()
	dp = ds(0).getDataPointByIndex(6) : dp.Color = &H5B7FB8 : dp.FillColor = &H5B7FB8
	dp = ds(1).getDataPointByIndex(6) : dp.Color = &H0B2A5B : dp.FillColor = &H0B2A5B
	On Error Resume Next
	oD.XAxis.ReverseDirection = True
	oD.YAxis.GapWidth = 60
	oChart.unlockControllers()
	Finish(oDoc, "ablation", W, H)
End Sub

Sub Learning
	Dim oDoc As Object, oChart As Object, oD As Object, oP As Object
	Dim W As Long, H As Long
	W = 20000 * gScale : H = 15000 * gScale
	oDoc = OpenCsv("learning_curve")
	oChart = AddChart(oDoc, False, W, H)
	oChart.lockControllers()
	XYLines(oChart, True)
	StyleCommon(oChart, "학습 자료 크기에 따른 성능", "학습에 쓴 천체 수", "AUC (기본 특징)")
	oD = oChart.Diagram
	oD.XAxis.Logarithmic = True
	oD.XAxis.AutoMin = False : oD.XAxis.Min = 1000 : oD.XAxis.AutoMax = False : oD.XAxis.Max = 30000
	IntFormat(oDoc, oD.XAxis)
	oD.YAxis.AutoMin = False : oD.YAxis.Min = 0.7 : oD.YAxis.AutoMax = False : oD.YAxis.Max = 0.9 : oD.YAxis.StepMain = 0.05
	Dim cols : cols = Array(C_FINAL, C_BASE)
	Dim i As Integer
	For i = 0 To 1
		oP = oD.getDataRowProperties(i)
		oP.LineColor = cols(i) : oP.LineWidth = 80
		oP.SymbolType = com.sun.star.chart.ChartSymbolType.SYMBOL0
		oP.SymbolSize = CreateSize(250)
		oP.FillColor = cols(i)
	Next
	S2(oChart, 0, cols(0), 80, 0)
	S2(oChart, 1, cols(1), 80, 0)
	oChart.unlockControllers()
	Finish(oDoc, "learning_curve", W, H)
End Sub

Sub Correction(name As String, xt As String)
	Dim oDoc As Object, oChart As Object, oD As Object, oP As Object
	Dim W As Long, H As Long
	W = 20000 * gScale : H = 14000 * gScale
	oDoc = OpenCsv(name)
	oChart = AddChart(oDoc, True, W, H)
	oChart.lockControllers()
	oD = oChart.createInstance("com.sun.star.chart.BarDiagram")
	oChart.setDiagram(oD)
	StyleCommon(oChart, "", xt, "천체 수")
	oD = oChart.Diagram
	oD.HasYAxisGrid = False
	Dim cols : cols = Array(C_RAND, C_FINAL)
	Dim i As Integer
	For i = 0 To 1
		oP = oD.getDataRowProperties(i)
		oP.FillColor = cols(i)
	Next
	S2(oChart, 0, cols(0), 0, 3)
	S2(oChart, 1, cols(1), 0, 3)
	On Error Resume Next
	oD.XAxis.TextCanOverlap = False
	oD.YAxis.GapWidth = 10
	oD.YAxis.Overlap = 0
	oChart.unlockControllers()
	Finish(oDoc, name, W, H)
End Sub

Sub Calibration
	Dim oDoc As Object, oChart As Object, oD As Object, oP As Object
	Dim W As Long, H As Long
	W = 15000 * gScale : H = 15000 * gScale
	oDoc = OpenCsv("calibration")
	oChart = AddChart(oDoc, False, W, H)
	oChart.lockControllers()
	XYLines(oChart, True)
	StyleCommon(oChart, "확률 보정", "예측 확률 P(|Δ| < τ)", "실제 비율")
	oD = oChart.Diagram
	oD.XAxis.AutoMin = False : oD.XAxis.Min = 0 : oD.XAxis.AutoMax = False : oD.XAxis.Max = 1 : oD.XAxis.StepMain = 0.2
	oD.YAxis.AutoMin = False : oD.YAxis.Min = 0 : oD.YAxis.AutoMax = False : oD.YAxis.Max = 1 : oD.YAxis.StepMain = 0.2
	Dim cols : cols = Array(C_FINAL, C_BASE, C_RAND)
	Dim i As Integer
	For i = 0 To 2
		oP = oD.getDataRowProperties(i)
		oP.LineColor = cols(i) : oP.FillColor = cols(i)
		If i < 2 Then
			oP.SymbolType = com.sun.star.chart.ChartSymbolType.SYMBOL0
			oP.SymbolSize = CreateSize(300)
			oP.LineStyle = com.sun.star.drawing.LineStyle.NONE
		Else
			oP.SymbolType = com.sun.star.chart.ChartSymbolType.NONE
			oP.LineStyle = com.sun.star.drawing.LineStyle.SOLID
			oP.LineWidth = 60
			Dash(oP, True)
		End If
	Next
	S2(oChart, 0, cols(0), 0, 3)
	S2(oChart, 1, cols(1), 0, 3)
	S2(oChart, 2, &H999999, 60, 2)
	Sym(oChart, 0, cols(0), 300, 0)
	Sym(oChart, 1, cols(1), 300, 1)
	Dim nos As New com.sun.star.chart2.Symbol
	nos.Style = com.sun.star.chart2.SymbolStyle.NONE
	oChart.getFirstDiagram().getCoordinateSystems()(0).getChartTypes()(0).getDataSeries()(2).Symbol = nos
	oChart.unlockControllers()
	Finish(oDoc, "calibration", W, H)
End Sub

' hero panels: observations of (9327), its folded TESS light curve, and the decision CDFs
Sub ObsX
	Dim oDoc As Object, oChart As Object, oD As Object, oP As Object, i As Integer
	Dim W As Long, H As Long
	W = 15000 : H = 13000
	oDoc = OpenCsv("obs_X")
	oChart = AddChart(oDoc, False, W, H)
	oChart.lockControllers()
	XYLines(oChart, True)
	StyleCommon(oChart, "", "첫 관측 이후 (년)", "밝기 변화 (등급, 위가 밝음)")
	oD = oChart.Diagram
	XAtBottom(oD)
	oD.YAxis.AutoMin = False : oD.YAxis.Min = -1 : oD.YAxis.AutoMax = False : oD.YAxis.Max = 1 : oD.YAxis.StepMain = 0.5
	oD.XAxis.AutoMin = False : oD.XAxis.Min = 0 : oD.XAxis.AutoMax = False : oD.XAxis.Max = 10 : oD.XAxis.StepMain = 2
	Dim cols : cols = Array(&HA6A6A6, C_BASE, &H263753, C_FINAL)
	For i = 0 To 3
		S2(oChart, i, cols(i), 0, 3)
		Sym(oChart, i, cols(i), 110, 0)
	Next
	oChart.unlockControllers()
	Finish(oDoc, "obs_X", W, H)
End Sub

Sub FoldX
	Dim oDoc As Object, oChart As Object, oD As Object, nos As Object
	Dim W As Long, H As Long
	W = 15000 : H = 11000
	oDoc = OpenCsv("fold_X")
	oChart = AddChart(oDoc, False, W, H)
	oChart.lockControllers()
	XYLines(oChart, True)
	StyleCommon(oChart, "", "자전 위상", "밝기 변화 (등급, 위가 밝음)")
	oD = oChart.Diagram
	XAtBottom(oD)
	oD.YAxis.AutoMin = False : oD.YAxis.Min = -0.8 : oD.YAxis.AutoMax = False : oD.YAxis.Max = 0.8 : oD.YAxis.StepMain = 0.4
	oD.XAxis.AutoMin = False : oD.XAxis.Min = 0 : oD.XAxis.AutoMax = False : oD.XAxis.Max = 2 : oD.XAxis.StepMain = 0.5
	S2(oChart, 0, C_BASE, 0, 3)
	Sym(oChart, 0, C_BASE, 90, 0)
	S2(oChart, 1, &H0B2A5B, 90, 0)
	Dim ns As New com.sun.star.chart2.Symbol
	ns.Style = com.sun.star.chart2.SymbolStyle.NONE
	oChart.getFirstDiagram().getCoordinateSystems()(0).getChartTypes()(0).getDataSeries()(1).Symbol = ns
	oChart.unlockControllers()
	Finish(oDoc, "fold_X", W, H)
End Sub

Sub Decision
	Dim oDoc As Object, oChart As Object, oD As Object, i As Integer
	Dim W As Long, H As Long
	W = 15000 : H = 11500
	oDoc = OpenCsv("decision")
	oChart = AddChart(oDoc, False, W, H)
	oChart.lockControllers()
	XYLines(oChart, True)
	StyleCommon(oChart, "", "극 허용 오차 τ (°)", "P(극 차이 < τ)")
	oD = oChart.Diagram
	oD.XAxis.AutoMin = False : oD.XAxis.Min = 0 : oD.XAxis.AutoMax = False : oD.XAxis.Max = 60 : oD.XAxis.StepMain = 10
	oD.YAxis.AutoMin = False : oD.YAxis.Min = 0 : oD.YAxis.AutoMax = False : oD.YAxis.Max = 1 : oD.YAxis.StepMain = 0.25
	S2(oChart, 0, C_FINAL, 90, 0)
	Sym(oChart, 0, C_FINAL, 220, 0)
	S2(oChart, 1, &H263753, 90, 1)
	Sym(oChart, 1, &H263753, 220, 1)
	S2(oChart, 2, &HC0392B, 70, 0)
	Dim ns As New com.sun.star.chart2.Symbol
	ns.Style = com.sun.star.chart2.SymbolStyle.NONE
	oChart.getFirstDiagram().getCoordinateSystems()(0).getChartTypes()(0).getDataSeries()(2).Symbol = ns
	oChart.unlockControllers()
	Finish(oDoc, "decision", W, H)
End Sub

Sub XAtBottom(oD As Object)
	On Error Resume Next
	oD.XAxis.CrossoverPosition = com.sun.star.chart.ChartAxisPosition.START
	oD.YAxis.CrossoverPosition = com.sun.star.chart.ChartAxisPosition.START
End Sub

' ================================================================ Nature Communications style savings curve (poster v3, figure 2)
Sub Main
	On Error GoTo Fail
	gIn = "file:///path/to/asteroid-ellipsoid-delta/figures/poster_data/"
	gOut = "file:///path/to/asteroid-ellipsoid-delta/figures/poster_lo/"
	gScale = 1 : gSuf = ""
	gStep = "savings30nc" : Log(gStep) : SavingsNC("savings_tau30_nc", 16)
	Log("done")
	StarDesktop.terminate()
	Exit Sub
Fail:
	Log("ERROR in " & gStep & " code " & Err & " line " & Erl & " " & Error$)
	StarDesktop.terminate()
End Sub

Sub SavingsNC(name As String, ymax As Double)
	Dim oDoc As Object, oChart As Object, oD As Object
	Dim W As Long, H As Long, i As Integer
	W = 16000 : H = 10500
	oDoc = OpenCsv("savings_tau30")
	oChart = AddChart(oDoc, False, W, H)
	oChart.lockControllers()
	XYLines(oChart, False)
	StyleCommon(oChart, "", "볼록 탐색 생략 비율 (%)", "생략 천체 중 틀린 판정 (%)")
	oD = oChart.Diagram
	oD.HasYAxisGrid = False
	oD.Wall.LineStyle = com.sun.star.drawing.LineStyle.SOLID
	oD.Wall.LineColor = &H1A1A1A : oD.Wall.LineWidth = 20
	oD.XAxis.LineColor = &H1A1A1A : oD.YAxis.LineColor = &H1A1A1A
	StyleText(oD.XAxisTitle, 16) : StyleText(oD.YAxisTitle, 16)
	StyleText(oD.XAxis, 14) : StyleText(oD.YAxis, 14) : StyleText(oChart.Legend, 13)
	oD.XAxisTitle.CharColor = &H1A1A1A : oD.YAxisTitle.CharColor = &H1A1A1A
	oD.XAxis.AutoMin = False : oD.XAxis.Min = 0 : oD.XAxis.AutoMax = False : oD.XAxis.Max = 100 : oD.XAxis.StepMain = 20
	oD.YAxis.AutoMin = False : oD.YAxis.Min = 0 : oD.YAxis.AutoMax = False : oD.YAxis.Max = ymax : oD.YAxis.StepMain = 4
	Dim cols : cols = Array(&HD62728, &H1A1A1A, &H8C8C8C, &HBDBDBD)
	Dim kinds : kinds = Array(0, 0, 1, 2)
	Dim ws : ws = Array(60, 35, 35, 35)
	For i = 0 To 3
		S2(oChart, i, cols(i), ws(i), kinds(i))
	Next
	oChart.unlockControllers()
	Finish(oDoc, name, W, H)
End Sub
