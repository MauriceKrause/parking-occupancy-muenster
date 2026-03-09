import pandas as pd
import warnings


def append_opening_status(df):
    # read opening hours of decks
    df_opening_hours = pd.read_csv('data/1a-raw/deck-opening-hours.csv',
                                   parse_dates=['Oeffnung1', 'Schliessung1', 'Oeffnung2', 'Schliessung2'],
                                   date_format='%H:%M')
    df_opening_hours['Oeffnung1'] = df_opening_hours['Oeffnung1'].dt.time
    df_opening_hours['Schliessung1'] = df_opening_hours['Schliessung1'].dt.time
    df_opening_hours['Oeffnung2'] = df_opening_hours['Oeffnung2'].dt.time
    df_opening_hours['Schliessung2'] = df_opening_hours['Schliessung2'].dt.time

    df = pd.merge(left=df,
                  right=df_opening_hours,
                  how='left')
    df['geoeffnet'] = (((df['Oeffnung1'] <= df['Uhrzeit']) & (df['Uhrzeit'] <= df['Schliessung1']))
                       | ((df['Oeffnung2'] <= df['Uhrzeit']) & (df['Uhrzeit'] <= df['Schliessung2'])))

    df.drop(['Oeffnung1', 'Schliessung1', 'Oeffnung2', 'Schliessung2'], axis='columns', inplace=True)

    return df


def only_open_hours(df):
    df.rename(columns={'ds': 'Zeitpunkt'}, inplace=True)
    df['Wochentag'] = df['Zeitpunkt'].dt.weekday
    df['Uhrzeit'] = df['Zeitpunkt'].dt.time
    df = append_opening_status(df)
    df = df[df['geoeffnet']]
    df.rename(columns={'Zeitpunkt': 'ds'}, inplace=True)
    df.drop(columns=['Wochentag', 'Uhrzeit', 'geoeffnet'], inplace=True)

    return df


def combine_historic_and_forecast_weather(historic_weather_filepath, forecast_weather_filepath):
    df_weather_historic = pd.read_csv(filepath_or_buffer=historic_weather_filepath,
                                      parse_dates=['Stunde'],
                                      date_format='%Y-%m-%d %H:%M:%S')
    df_weather_forecast = pd.read_csv(filepath_or_buffer=forecast_weather_filepath,
                                      parse_dates=['Stunde'],
                                      date_format='%Y-%m-%d %H:%M:%S')

    return pd.concat([df_weather_historic, df_weather_forecast], ignore_index=True)


def generate_dates_from_model_end_to_weather_data_end(prophet_model, weather_data):
    return pd.DataFrame({
        'ds': pd.date_range(start=prophet_model.history_dates.max(),
                            end=weather_data['Stunde'].max() + pd.tseries.offsets.Hour(n=1),
                            # Offset, da Prediction bis zum Ende der Stunde erfolgen kann
                            freq='5Min',
                            inclusive='right')
    })


def cartesian_product_dates_and_decks(dates, decks):
    return pd.merge(left=dates,
                    right=pd.Series(decks, name='Parkplatz'),
                    how='cross')


def make_complete_prediction_dataframe(prophet_model, garage_name):
    df_weather = combine_historic_and_forecast_weather('data/3-processed/weather-historic.csv',
                                                       'data/3-processed/weather-forecast.csv')

    # Ende der Vorhersage soll beim Ende der Wetterdaten liegen.
    # Hier zunächst für mehr Tage in die Zukunft, als Wetterdaten vorliegen. Und nach dem Merge überschüssige entfernen.
    df = prophet_model.make_future_dataframe(periods=12
                                                     * 24
                                                     * ((
                                                                df_weather[
                                                                    'Stunde'].max() - prophet_model.history_dates.max()).days + 3),
                                             freq='5Min')  # 12/Stunde * 24 Stunden/Tag * Anzahl der Tage (inkl. Puffer)

    df['Parkplatz'] = garage_name
    df = only_open_hours(df)
    df.drop(columns=['Parkplatz'], inplace=True)

    df = pd.merge(left=df,
                  right=df_weather,
                  how='left',
                  left_on=df['ds'].dt.floor('h'),
                  right_on='Stunde',
                  indicator=True)

    df.dropna(how='all',
              subset=['Temperatur_C', 'Niederschlag_mm', 'Bewölkung_vH'],
              inplace=True)

    if len(df[df['_merge'] != 'both']) != 0:
        warnings.warn('This should not have happened. Excess data is ignored.')
        df = df[df['_merge'] == 'both']

    df.drop(columns=['_merge'], inplace=True)
    df.drop(columns=['Stunde'], inplace=True)

    return df
