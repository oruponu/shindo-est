// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The Japanese text of the page. This is the only file of the
 * repository that may hold Japanese.
 */

import {Messages} from '../messages';

/** The Japanese messages of the page. */
export const ja: Messages = {
  pageTitle: '震度の予測と観測',
  scenarioTitle: '震源を指定して予測',
  documentTitle: '震度の予測と観測 | shindo-est',
  classLabels: ['1未満', '1', '2', '3', '4', '5弱', '5強', '6弱', '6強', '7'],

  languageName: '日本語',
  languageSwitchLabel: '英語で表示する',
  settingsOpen: 'データと設定',

  quakeNavLabel: '地震を選択',
  quakePrevious: '前の地震',
  quakeChoose: '地震を選択',
  quakeNext: '次の地震',
  customSource: '震源を指定',
  quakeDepth: '深さ',
  quakeObservedMax: '最大震度',
  quakeNoRecord: '記録なし',
  trainingNotice:
    '公開モデルの学習期間中に発生した地震です。未知の地震に対する精度の評価には使用できません。',

  mapsLabel: '震度分布',
  mapTabsLabel: '表示する地図',
  methodEquation: '距離減衰式',
  methodObserved: '観測',
  methodLocalModel: '読み込んだモデル',
  plotsLabel: '観測点ごとの震度階級を色で示した地図',
  mapLabel: name => `${name}の地図。地図はすべて連動します。`,
  mapSelect: position => `${position}枚目の地図に表示する項目`,
  mapMoveLeft: name => `「${name}」を左へ移動`,
  mapMoveRight: name => `「${name}」を右へ移動`,
  mapRemove: name => `「${name}」の地図を閉じる`,
  mapAdd: name => `「${name}」の地図を追加`,
  zoomIn: '拡大',
  zoomOut: '縮小',
  resetView: '初期の範囲に戻す',
  baseMapAttribution: '地図データ：気象庁GISデータ（加工）',

  legendLabel: '震度の凡例',
  legendTitle: '震度',
  epicenter: '震央',
  extentLabel: '表示範囲',
  viewNear: '震央付近',
  viewAll: '全体',

  loading: 'モデルと観測データを読み込んでいます…',
  modelLoading: name => `「${name}」を読み込んでいます…`,
  modelLoadFailed: (name, reason) =>
    `「${name}」を読み込めませんでした（${reason}）。`,
  loadFailed: reason => `データを読み込めませんでした（${reason}）。`,
  drawFailed: reason => `この地震を表示できませんでした（${reason}）。`,
  noData: '公開データがありません。',
  summaryComparisonLabel: '予測と観測の震度階級の比較',
  summaryCountLabel: '震源を指定した予測',
  // \u3000 is an ideographic space between the heading and its count.
  summaryCompared: count => `比較した観測点\u3000${count}地点`,
  summaryComparedNote:
    '同じ階級と見逃しは、震度1以上の観測と各手法の予測がそろう地点で集計しています。見逃しは、震度1以上を観測した地点のうち震度1未満と予測した割合です。空振りは、震度1以上と予測した地点のうち観測記録がない割合です。',
  summaryComparedNoteModel:
    '同じ階級と見逃しは、表示しているすべてのモデルの予測と震度1以上の観測がそろう地点で集計しています。見逃しは、震度1以上を観測した地点のうち震度1未満と予測した割合です。空振りは、震度1以上と予測した地点のうち観測記録がない割合です。',
  // \u200b lets a narrow heading break between its words.
  summarySameClass: '同じ\u200b階級',
  summaryMiss: '見逃し',
  summaryFalseAlarm: '空振り',
  summaryMaxObserved: label => `最大震度（観測${label}）`,
  summaryMax: '最大震度',
  summaryPredicted: count => `予測した地点\u3000${count}地点`,
  summaryFelt: '震度1以上',
  summaryStrong: '震度5強以上',
  summaryStations: count => `${count}地点`,
  arvFixed: '全地点の地盤増幅度（ARV）を1.0として計算しています。',
  arvTable: '地盤増幅度（ARV）は、読み込んだ表の値を使用しています。',
  stationTermNote:
    '観測点項のモデルは、観測点項（周囲の観測点と比較した揺れやすさ）も使用しています。',
  equationSkippedDeep:
    '震源の深さが150 kmを超えるため、距離減衰式では予測しません。',
  detailsBreakdown: '内訳と観測点',
  detailsStations: '観測点一覧',
  breakdownTab: '内訳',
  breakdownTitle: '比較の内訳',
  breakdownCompared: count => `観測との階級差（${count}地点）`,
  breakdownDifferences: {
    under2: '2階級以上低い',
    under1: '1階級低い',
    same: '同じ階級',
    over1: '1階級高い',
    over2: '2階級以上高い',
  },
  breakdownCaptureTitle: '観測震度別の捕捉率',
  breakdownCaptures: {
    capture1: '震度1以上',
    capture4: '震度4以上',
    capture5Lower: '震度5弱以上',
    capture5Upper: '震度5強以上',
    capture6Lower: '震度6弱以上',
  },
  breakdownCaptureNote:
    '各行の震度以上を観測した地点のうち、予測もその震度以上だった割合です。',
  breakdownPredicted: '予測した全地点',
  breakdownFelt: '震度1以上',
  breakdownUnrecorded: 'うち観測記録なし',
  breakdownStrong: '震度5強以上',
  breakdownHelp:
    '数字を選択すると、その地点だけを観測点一覧に表示します。各地図ではほかの地点を薄く表示します。',
  stationsName: '観測点',
  stationsHelp:
    'いずれかの地図で震度1以上の地点です。行を選択すると、各地図のその観測点に印を付けます。',
  stationsLegend:
    '「—」は、観測では記録なし、予測では計算の対象外を意味します。',
  stationsLegendScenario: '「—」は計算の対象外を意味します。',
  stationsNone: '震度1以上の観測点はありません。',
  stationsSearch: '観測点名で検索',
  stationsNoMatch: '該当する観測点はありません。観測点名を変更してください。',
  stationsFilter: (method, condition) =>
    `${method}の予測が${condition}地点だけを表示しています。`,
  stationsFilterConditions: {
    under2: '観測より2階級以上低い',
    under1: '観測より1階級低い',
    same: '観測と同じ階級の',
    over1: '観測より1階級高い',
    over2: '観測より2階級以上高い',
    capture1: '震度1以上の',
    capture4: '震度4以上の',
    capture5Lower: '震度5弱以上の',
    capture5Upper: '震度5強以上の',
    capture6Lower: '震度6弱以上の',
    felt: '震度1以上の',
    unrecorded: '震度1以上で、観測記録なしの',
    strong: '震度5強以上の',
  },
  stationsFilterObserved: condition =>
    `観測が${condition}地点だけを表示しています。`,
  stationsFilterClear: 'すべて表示',
  methodsOpen: '計算方法',

  disclaimer:
    'このページのモデルは手法の検証用で、防災情報としての利用は想定していません。\n予測した震度は過去の観測に基づく推定で、気象庁の情報ではありません。\n地震動の予報業務には、気象業務法第17条に基づく気象庁長官の許可が必要です。許可を受けずに、予測した震度を予報として第三者に反復・継続して提供することはできません。',
  disclaimerShort:
    '手法の検証用のデモで、防災情報としての利用は想定していません。予測した震度は気象庁の情報ではありません。',
  attributionShort:
    '震源・震度・観測点・地図は気象庁のデータを加工して表示しています。',
  aboutOpen: 'このページについて',
  sourcesLink: '出典とライセンス',
  sourcesTitle: '出典とライセンス',
  sourcesQuakesTerm: '震源・震度・観測点',
  sourcesQuakesBefore: '気象庁の',
  sourcesQuakesLink: '震度データベース',
  sourcesQuakesBetween: 'と',
  sourcesStationsLink: '震度観測点の一覧',
  sourcesStationsHref:
    'https://www.data.jma.go.jp/eqev/data/bulletin/shindo.html',
  sourcesQuakesAfter: 'のデータを加工して使用しています。',
  sourcesRetrieved: date => `${date}に取得`,
  sourcesBaseMapTerm: '地図',
  sourcesBaseMapBefore: '気象庁の',
  sourcesBaseMapLink: '予報区等GISデータ',
  sourcesBaseMapData:
    '（地震情報／細分区域2024年5月20日版、地震情報／都道府県等2019年1月25日版）を、',
  sourcesLicenseLink: '公共データ利用規約（第1.0版）',
  sourcesBaseMapEdited:
    'に従って使用しています。地図はshindo-estが加工したもので、気象庁が作成したものではありません。気象庁は、このデータについて次のように記載しています。',
  // \u3000 is the ideographic space of JMA's text.
  sourcesApproval:
    '「この地図の作成に当たっては、国土地理院長の承認を得て、同院発行の数値地図25000（空間データ基盤）、数値地図（国土基本情報）、電子国土基本図（地図情報）を使用した。（承認番号\u3000平30情使 第401号・令２情使 第125号・令３情使 第90号・令３情使 第123号・令３情使 第648号・令４情使 第437号・令５情使 第71号・令６情使 第382号・令７情使 第395号）」',
  sourcesModelTerm: 'モデルとソフトウェア',
  sourcesModelCard: 'モデルの説明',
  sourcesNotices: 'サードパーティーライセンス',

  close: '閉じる',
  chooserTitle: '地震を選択',
  chooserFilter: '震央地名や発生年で検索',
  chooserFound: count => `${count}件`,
  chooserAfter: '公開モデルの学習期間後（2025年以降）',
  chooserDuring: '公開モデルの学習期間中（2004〜2024年）',
  chooserNone: '該当する地震はありません。震央地名や発生年を変更してください。',
  aboutTitle: 'このページについて',
  aboutPurpose:
    'このページは、学習モデルで予測した震度を過去の地震の観測と比較して、手法を検証するためのデモです。',
  aboutEstimate:
    '予測した震度は過去の観測に基づく推定で、気象庁の情報ではありません。防災情報としての利用は想定していません。',
  aboutForecast:
    '地震動の予報業務には、気象業務法第17条に基づく気象庁長官の許可が必要です。許可を受けずに、予測した震度を予報として第三者に反復・継続して提供することはできません。',
  aboutConfirm: '確認しました',
  methodsTitle: '計算方法と比較の条件',
  methodsModelTitle: '学習モデル',
  methodsModel:
    '公開モデルは、いずれも2004〜2024年の地震の記録を使用して学習しています。学習期間中に発生した地震では、その地震の記録を学習に使用したことが結果に影響している可能性があります。',
  methodsModels:
    '観測点項は、周囲35 km以内の観測点と比較してどれだけ揺れやすいか（揺れにくいか）を、過去の記録から観測点ごとに算出した値です。観測点項のモデルはこの値を使用して、値のない観測点では0とします。ARVなしのモデルが使用する観測点の情報は、位置だけです。',
  methodsEquationBefore: '',
  methodsEquationSource: '司・翠川（1999）',
  methodsEquationBetween:
    'の地殻内地震の係数でS波速度600 m/sの基盤の最大速度を算出し、地盤増幅度と0.9を掛けて地表の最大速度とします。これを',
  methodsIntensitySource: '翠川ほか（1999）',
  methodsEquationAfter:
    'の式で計測震度に換算します。観測点ごとの補正や深発地震の補正はしません。',
  methodsArv:
    '公開モデルは、いずれも全地点の地盤増幅度（ARV）を1.0として学習しています。比較の条件を統一するため、距離減衰式でも全地点で1.0を使用します。ARVを使用するモデルを読み込んだ場合は、距離減衰式でも読み込んだ表のARVを使用します。距離減衰式には観測点項を使用しません。',
  methodsRangeCount: (stations, withinRange) =>
    `今回の${stations}地点のうち、距離減衰式を導出したデータの範囲内にあるのは${withinRange}地点です。範囲外の計算結果も含めて表示しています。`,
  methodsRangeSkipped:
    '震源の深さが150 kmを超えるため、距離減衰式は計算しません。',
  methodsRangeTitle: '式の導出に使用されたデータの範囲',
  methodsRange:
    'モーメントマグニチュード（Mw）5.8〜8.3、深さ6〜120 kmです。震源距離の上限はMw 7.0以上で300 km、6.6以上で200 km、6.3以上で150 km、それ未満で100 kmです。範囲外の値は外挿です。深さが150 kmを超える地震は、距離減衰式では予測しません。',
  methodsDistance:
    '気象庁マグニチュードから0.171を引いてMwを算出します。断層までの距離には、Mwで推定した断層長の半分を震源距離から引いた値と3 kmのうち大きい方を使用します。',
  methodsComparisonTitle: '震度階級の一致',
  methodsComparison:
    '表示しているすべてのモデルの予測、距離減衰式の予測、観測がすべてそろう地点だけで集計します。距離減衰式を表示しないときも、同じ地点で集計します。距離減衰式を計算しない地震では、表示しているすべてのモデルの予測と観測がそろう地点で集計します。ただし空振りは、各手法が震度1以上と予測したすべての地点のうち観測記録がない割合です。予測が震度1未満で観測が震度1なら、差は1階級です。震源を指定して予測した場合は、観測と比較しません。地図には震度1以上の地点を表示します。',
  settingsTitle: 'データと設定',
  settingsOffsetTitle: '予測のオフセット',
  settingsOffsetHelp:
    'オフセットは、すべてのモデルに適用します。距離減衰式には適用しません。初期値は0です。+0.2にすると、各モデルは回帰で推定した計測震度に0.2を加算して、有感になる確率も引き上げます。',
  settingsDataTitle: '使用中のデータ',
  settingsModel: (name, modelId) => `${name}：${modelId}`,
  settingsStationTerm: '観測点項：モデルに含まれる表の値（表にない観測点は0）',
  settingsStations: stationListDate => `観測点一覧：${stationListDate}時点`,
  settingsStationsFile: count =>
    `観測点一覧：読み込んだファイル（${count}地点）`,
  settingsArvUniform: 'ARV：全地点で1.0',
  settingsArvTable: count => `ARV：読み込んだ表（${count}地点）`,
  settingsWaiting: modelId =>
    `${modelId}はARVを使用するモデルです。ARV表を読み込むと、このモデルで予測します。`,
  settingsLocalTitle: '手元のデータを使用',
  settingsLocalHelp:
    'モデル（.bin）・ARV表（.csv）・観測点一覧（.dat）・地震（.json）を選択するか、このページにドロップしてください。ファイルはブラウザ内だけで処理します。',
  settingsChooseFiles: 'ファイルを選択',
  settingsRestore: '公開データに戻す',
  fileReading: '読み込んでいます…',
  fileRead: name => `${name}：読み込みました`,
  fileFailed: (name, reason) => `${name}：読み込めませんでした（${reason}）`,
  fileUnknown: name =>
    `${name}：モデル・ARV表・観測点一覧・地震のいずれのファイルでもありません`,
  settingsResultsTitle: '計算結果',
  settingsSites: count => `モデルで${count}地点の震度を予測しました。`,
  settingsWithoutArv: count =>
    `ARV表にない${count}地点は、すべての手法で予測から除外しました。`,
  settingsSaveCsv: 'モデルの予測をCSVで保存',
  settingsTimeRuns: '20回の計算時間を計測',
  settingsTiming: '計測しています…',
  settingsTimed: (name, milliseconds, count) =>
    `${name}：20回の計算時間の中央値は${milliseconds}ミリ秒（${count}地点）`,
  settingsTimingFailed: (name, reason) =>
    `${name}：計測できませんでした（${reason}）`,
  sourceHelpScenario: stationListDate =>
    `指定した震源で予測します。対象は${stationListDate}時点で運用中の観測点です。深さが150 km以下なら、距離減衰式でも予測します。`,
  sourceHelpScenarioFile:
    '指定した震源で予測します。対象は読み込んだ観測点一覧で運用中となっている観測点です。深さが150 km以下なら、距離減衰式でも予測します。',
  sourceLatitude: '緯度（度）',
  sourceLongitude: '経度（度）',
  sourceDepth: '深さ（km）',
  sourceMagnitude: 'マグニチュード（Mj）',
  sourceInvalid: {
    latitude: '緯度には-90〜90の値を入力してください。',
    longitude: '経度には-180〜180の値を入力してください。',
    depth: '深さには0〜700の値を入力してください。',
    magnitude: 'マグニチュードには0より大きく10未満の値を入力してください。',
  },
  sourceCancel: 'キャンセル',
  sourceSubmit: '予測する',
};
